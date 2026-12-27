// Packed values, cotangents and dispatch state belong to the invocation.
#include <stddef.h>
#include <stdbool.h>
#include <unistd.h>

enum { RC_MAX_INPUTS = 64, RC_RANK = 64, RC_SLOTS = 127, RC_PTRS = 129 };
typedef uint64_t RCMask;
#define RC_BIT(i) (UINT64_C(1) << (i))
static inline RCMask rc_all(S n) {
    return n == 64 ? UINT64_MAX : RC_BIT(n) - 1;
}

// Each slot has a native layout and one consumer layout.
typedef struct {
    S rank, size;
    int64_t dims[RC_RANK];
    int labels[RC_RANK];
} RCLayout;
typedef struct {
    S count, rank;
    S dims[RC_RANK], stride[RC_RANK];
} RCIndex;

typedef struct {
    RCIndex take, sum;
    int repeat[RC_RANK];
    bool diagonal, identity;
} RCMap;

static void rc_build_map(RCMap *, const RCLayout *, const int64_t *, const RCLayout *);
typedef struct {
    RCLayout native, packed;
    RCMap pack, unpack;
    RCMask leaves;
    S left, right, b, m, n, k;
} RCSlot;
typedef struct rc_plan {
    uint64_t id, pool_id;
    pid_t owner_pid;
    _Atomic size_t refcount;
    S count, unit;
    RCMask conjugate, active;
    RCSlot slot[];
} RCEinsumPlan;

// Token removal blocks new leases while existing dispatches drain.
static pthread_mutex_t rc_pools_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t rc_pools_idle = PTHREAD_COND_INITIALIZER;
static Pool *rc_pools;
static uint64_t rc_next_pool = 1;
static _Atomic(Pool *) g_default_pool;

static pthread_mutex_t g_plan_table_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t rc_trace_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t rc_atfork_once = PTHREAD_ONCE_INIT;
static int rc_atfork_status;
static S rc_cpu_load[CPU_SETSIZE];

static void rc_fork_prepare(void) {
    pthread_mutex_lock(&g_plan_table_lock);
    pthread_mutex_lock(&rc_pools_lock);
    pthread_mutex_lock(&rc_trace_lock);
}
static void rc_fork_parent(void) {
    pthread_mutex_unlock(&rc_trace_lock);
    pthread_mutex_unlock(&rc_pools_lock);
    pthread_mutex_unlock(&g_plan_table_lock);
}
static void rc_fork_child(void) {
    // Keep token counters monotonic across fork so stale handles cannot alias new pools.
    rc_trace_lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    rc_pools_lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    rc_pools_idle = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    g_plan_table_lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    rc_pools = NULL;
    atomic_store(&g_default_pool, NULL);
    memset(rc_cpu_load, 0, sizeof(rc_cpu_load));
}
static void rc_install_atfork(void) {
    rc_atfork_status = pthread_atfork(rc_fork_prepare, rc_fork_parent, rc_fork_child);
}
static int rc_fork_ready(void) {
    return !pthread_once(&rc_atfork_once, rc_install_atfork) && !rc_atfork_status;
}

// Reserve CPUs before spawning workers so other pools see the assignment.
static void rc_cpu_assign(Pool *p, cpu_set_t allowed, const int *cpus, int pin) {
    pthread_mutex_lock(&rc_pools_lock);
    for (S i = 0; i < p->capacity; ++i) {
        int best = -1;
        if (pin) {
            if (cpus)
                best = cpus[i];
            else {
                for (int c = 0; c < CPU_SETSIZE; ++c)
                    if (CPU_ISSET(c, &allowed) && (best < 0 || rc_cpu_load[c] < rc_cpu_load[best]))
                        best = c;
                CPU_CLR(best, &allowed);
            }
            ++rc_cpu_load[best];
        }
        p->lanes[i].cpu = best;
    }
    pthread_mutex_unlock(&rc_pools_lock);
}

static void rc_pool_add(Pool *p) {
    pthread_mutex_lock(&rc_pools_lock);
    p->pool_id = rc_next_pool++;
    p->next_pool = rc_pools;
    rc_pools = p;
    pthread_mutex_unlock(&rc_pools_lock);
}
static void rc_pool_remove(Pool *p) {
    pthread_mutex_lock(&rc_pools_lock);
    Pool **link = &rc_pools;
    while (*link && *link != p)
        link = &(*link)->next_pool;
    if (*link)
        *link = p->next_pool;
    if (atomic_load(&g_default_pool) == p)
        atomic_store(&g_default_pool, NULL);
    while (p->ffi_users)
        pthread_cond_wait(&rc_pools_idle, &rc_pools_lock);
    // Release reservations even for workers that failed to start.
    for (S i = 0; i < p->capacity; ++i) {
        int cpu = p->lanes[i].cpu;
        if (cpu >= 0) {
            --rc_cpu_load[cpu];
            p->lanes[i].cpu = -1;
        }
    }
    pthread_mutex_unlock(&rc_pools_lock);
}
uint64_t rc_pool_token(Pool *p, int make_default) {
    // The caller holds Pool.lock through token lookup.
    if (p && p->owner_pid != getpid())
        return 0;
    if (make_default) {
        pthread_mutex_lock(&rc_pools_lock);
        atomic_store(&g_default_pool, p);
        pthread_mutex_unlock(&rc_pools_lock);
    }
    return p ? p->pool_id : 0;
}
static Pool *rc_pool_acquire(uint64_t token) {
    pthread_mutex_lock(&rc_pools_lock);
    Pool *p = token ? rc_pools : atomic_load(&g_default_pool);
    while (p && token && p->pool_id != token)
        p = p->next_pool;
    if (p && p->owner_pid != getpid())
        p = NULL;
    if (p)
        ++p->ffi_users;
    pthread_mutex_unlock(&rc_pools_lock);
    return p;
}
static void rc_pool_release(Pool *p) {
    pthread_mutex_lock(&rc_pools_lock);
    if (!--p->ffi_users)
        pthread_cond_broadcast(&rc_pools_idle);
    pthread_mutex_unlock(&rc_pools_lock);
}

typedef struct {
    RCEinsumPlan **entries;
    S capacity, size;
    uint64_t next;
} RCPlanTable;
static RCPlanTable rc_plans = {.next = 1};

static S rc_find(RCPlanTable *t, uint64_t id) {
    S i = id % t->capacity;
    while (t->entries[i] && t->entries[i]->id != id)
        i = (i + 1) % t->capacity;
    return i;
}
static uint64_t rc_register(RCEinsumPlan *a) {
    RCPlanTable *t = &rc_plans;
    pthread_mutex_lock(&g_plan_table_lock);
    if (!t->next)
        goto fail;
    if (t->size * 2 >= t->capacity) {
        RCPlanTable tmp = {.capacity = t->capacity ? t->capacity * 2 : 32};
        tmp.entries = calloc(tmp.capacity, sizeof(*tmp.entries));
        if (!tmp.entries)
            goto fail;
        for (S j = 0; j < t->capacity; ++j) {
            RCEinsumPlan *q = t->entries[j];
            if (q)
                tmp.entries[rc_find(&tmp, q->id)] = q;
        }
        free(t->entries);
        t->capacity = tmp.capacity;
        t->entries = tmp.entries;
    }
    uint64_t id = a->id = t->next++;
    atomic_init(&a->refcount, 1);
    t->entries[rc_find(t, id)] = a;
    ++t->size;
    pthread_mutex_unlock(&g_plan_table_lock);
    return id;
fail:
    pthread_mutex_unlock(&g_plan_table_lock);
    free(a);
    return 0;
}
static RCEinsumPlan *rc_plan_acquire(uint64_t id) {
    pthread_mutex_lock(&g_plan_table_lock);
    RCEinsumPlan *p = rc_plans.size ? rc_plans.entries[rc_find(&rc_plans, id)] : NULL;
    if (p)
        atomic_fetch_add(&p->refcount, 1);
    pthread_mutex_unlock(&g_plan_table_lock);
    return p;
}
static void rc_plan_release(RCEinsumPlan *a) {
    if (atomic_fetch_sub(&a->refcount, 1) == 1)
        free(a);
}
int rc_plan_unregister(uint64_t id) {
    pthread_mutex_lock(&g_plan_table_lock);
    RCPlanTable *t = &rc_plans;
    S i = t->size ? rc_find(t, id) : 0;
    RCEinsumPlan *a = t->size ? t->entries[i] : NULL;
    if (a) {
        t->entries[i] = NULL;
        // Reinsert the collision chain to preserve probe reachability.
        for (i = (i + 1) % t->capacity; t->entries[i]; i = (i + 1) % t->capacity) {
            RCEinsumPlan *q = t->entries[i];
            t->entries[i] = NULL;
            t->entries[rc_find(t, q->id)] = q;
        }
        if (!--t->size) {
            free(t->entries);
            t->entries = NULL;
            t->capacity = 0;
        }
    }
    pthread_mutex_unlock(&g_plan_table_lock);
    if (!a)
        return -2;
    rc_plan_release(a);
    return 0;
}

static int rc_axis(const RCLayout *x, int label) {
    for (S j = 0; j < x->rank; ++j)
        if (x->labels[j] == label)
            return (int)j;
    return -1;
}
static bool rc_append(RCLayout *x, int label, S dim) {
    if (x->rank >= RC_RANK || !dim || dim > INT_MAX || x->size > PTRDIFF_MAX / 16 / dim)
        return false;
    x->labels[x->rank] = label;
    x->dims[x->rank++] = (int64_t)dim;
    x->size *= dim;
    return true;
}
typedef struct {
    S extent;
    RCMask use;
    int output;
} RCLabel;

// Shared labels used outside this subtree remain batch axes.
static bool rc_binary(RCEinsumPlan *p, RCLabel *labels, S i, S left, S right) {
    RCSlot *c = p->slot + i, *a = p->slot + left, *b = p->slot + right;
    c->left = left;
    c->right = right;
    c->leaves = a->leaves | b->leaves;
    c->b = c->m = c->n = c->k = 1;
    a->packed.size = b->packed.size = c->native.size = 1;
    enum { BATCH_AXIS, LEFT_AXIS, SUM_AXIS, RIGHT_AXIS };
    for (int phase = BATCH_AXIS; phase <= RIGHT_AXIS; ++phase) {
        RCLayout *x = phase == RIGHT_AXIS ? &b->native : &a->native;
        for (S j = 0; j < x->rank; ++j) {
            int v = x->labels[j];
            RCLabel h = labels[v];
            bool in_a = (h.use & a->leaves) != 0;
            bool in_b = (h.use & b->leaves) != 0;
            bool keep = h.output || (h.use & ~c->leaves);
            if (!keep && !(in_a && in_b))
                continue;
            int kind = !in_a ? RIGHT_AXIS : !in_b ? LEFT_AXIS : keep ? BATCH_AXIS : SUM_AXIS;
            if (kind != phase || rc_axis(x, v) != (int)j)
                continue;
            S *dim = kind == LEFT_AXIS    ? &c->m
                     : kind == RIGHT_AXIS ? &c->n
                     : kind == BATCH_AXIS ? &c->b
                                          : &c->k;
            if (*dim > INT_MAX / h.extent)
                return false;
            *dim *= h.extent;
            if ((in_a && !rc_append(&a->packed, v, h.extent)) ||
                (in_b && !rc_append(&b->packed, v, h.extent)) ||
                (keep && !rc_append(&c->native, v, h.extent)))
                return false;
        }
    }
    return true;
}

// Descriptor order is input ranks and label/extent pairs, output rank and labels, then slot pairs.
uint64_t rc_plan_create(uint64_t pool_id, S n, S unit, RCMask conjugate, RCMask active,
                        const int64_t *code, S length) {
    if (!rc_fork_ready() || !code || !n || n > RC_MAX_INPUTS || (unit != 8 && unit != 16) ||
        ((conjugate | active) & ~rc_all(n)))
        return 0;
    RCEinsumPlan *p = calloc(1, sizeof(*p) + (2 * n - 1) * sizeof(RCSlot));
    if (!p)
        return 0;
    p->count = n;
    p->unit = unit;
    p->conjugate = conjugate;
    p->active = active;
    p->pool_id = pool_id;
    p->owner_pid = getpid();
    RCLabel *labels = calloc(n * RC_RANK, sizeof(*labels));
    bool live[RC_SLOTS] = {false};
    S pos = 0;
    if (!labels)
        goto fail;
    for (S i = 0; i < n; ++i) {
        RCLayout *x = &p->slot[i].native;
        p->slot[i].leaves = RC_BIT(i);
        live[i] = true;
        x->size = 1;
        if (pos >= length)
            goto fail;
        S rank = code[pos++];
        if (rank > RC_RANK || rank > (length - pos) / 2)
            goto fail;
        for (S j = 0; j < rank; ++j) {
            S v = code[pos++], d = code[pos++];
            if (v >= n * RC_RANK || !d || d > INT_MAX)
                goto fail;
            RCLabel *h = labels + v;
            int prev = rc_axis(x, (int)v);
            if ((prev >= 0 && x->dims[prev] != (int64_t)d) ||
                (h->extent > 1 && d > 1 && h->extent != d) || !rc_append(x, (int)v, d))
                goto fail;
            h->use |= RC_BIT(i);
            if (d > h->extent)
                h->extent = d;
        }
    }
    RCLayout *out = &p->slot[2 * n - 2].packed;
    out->size = 1;
    if (pos >= length)
        goto fail;
    S rank = code[pos++];
    if (rank > RC_RANK || rank > length - pos)
        goto fail;
    for (S i = 0; i < rank; ++i) {
        S v = code[pos++];
        if (v >= n * RC_RANK || labels[v].output || !rc_append(out, (int)v, labels[v].extent))
            goto fail;
        labels[v].output = 1;
    }
    if (length - pos != 2 * (n - 1))
        goto fail;
    for (S i = n; i < 2 * n - 1; ++i) {
        S a = code[pos++], b = code[pos++];
        if (a >= i || b >= i || a == b || !live[a] || !live[b] || !rc_binary(p, labels, i, a, b))
            goto fail;
        live[a] = live[b] = false;
        live[i] = true;
    }
    for (S i = 0; i < 2 * n - 1; ++i) {
        RCSlot *s = p->slot + i;
        rc_build_map(&s->pack, &s->native, NULL, &s->packed);
        rc_build_map(&s->unpack, &s->packed, NULL, &s->native);
    }
    free(labels);
    return rc_register(p);
fail:
    free(labels);
    free(p);
    return 0;
}

// Thread-local shapes survive plan eviction until the next query on this thread.
int rc_plan_get_meta(uint64_t id, S *n, S *unit, S *rank, const int64_t **dims, const S **ranks,
                     const int64_t *const **shapes) {
    static _Thread_local int64_t shape[RC_MAX_INPUTS + 1][RC_RANK];
    static _Thread_local const int64_t *data[RC_MAX_INPUTS];
    static _Thread_local S lengths[RC_MAX_INPUTS];
    if (!n || !unit || !rank || !dims || !ranks || !shapes)
        return -1;
    RCEinsumPlan *p = rc_plan_acquire(id);
    if (!p)
        return -2;
    *n = p->count;
    *unit = p->unit;
    for (S i = 0; i < *n; ++i) {
        const RCLayout *x = &p->slot[i].native;
        lengths[i] = x->rank;
        memcpy(shape[i], x->dims, x->rank * sizeof(int64_t));
        data[i] = shape[i];
    }
    RCLayout *y = &p->slot[2 * (*n) - 2].packed;
    *rank = y->rank;
    memcpy(shape[*n], y->dims, y->rank * sizeof(int64_t));
    *dims = shape[*n];
    *ranks = lengths;
    *shapes = data;
    rc_plan_release(p);
    return 0;
}

static int rc_trans(S unit, int sigma) {
    return unit == 16 && sigma ? 113 : 112;
}

// Physical slot labels follow first occurrence in the input descriptor.
int rc_plan_describe(uint64_t id, int sigma, int64_t *out, S cap) {
    if (!out)
        return -1;
    RCEinsumPlan *a = rc_plan_acquire(id);
    if (!a)
        return -2;
    S n = 0;
#define RC_WRITE(value)                                                                            \
    do {                                                                                           \
        if (n >= cap)                                                                              \
            goto short_buffer;                                                                     \
        out[n++] = (int64_t)(value);                                                               \
    } while (0)
    RC_WRITE(a->count);
    RC_WRITE(a->conjugate);
    RC_WRITE(a->active);
    RC_WRITE(rc_trans(a->unit, sigma));
    for (S j = 0; j < 2 * a->count - 1; ++j) {
        const RCSlot *s = a->slot + j;
        RC_WRITE(s->native.rank);
        for (S i = 0; i < s->native.rank; ++i)
            RC_WRITE(s->native.labels[i]);
        RC_WRITE(s->packed.rank);
        for (S i = 0; i < s->packed.rank; ++i)
            RC_WRITE(s->packed.labels[i]);
        if (j >= a->count) {
            RC_WRITE(s->left);
            RC_WRITE(s->right);
            RC_WRITE(s->b);
            RC_WRITE(s->m);
            RC_WRITE(s->n);
            RC_WRITE(s->k);
        }
    }
#undef RC_WRITE
    rc_plan_release(a);
    return (int)n;
short_buffer:
    rc_plan_release(a);
    return -1;
}

static S rc_offset(const RCIndex *x, S i) {
    S pos = 0;
    for (S j = x->rank; j-- > 0;) {
        pos += i % x->dims[j] * x->stride[j];
        i /= x->dims[j];
    }
    return pos;
}

static bool rc_same(const RCLayout *a, const RCLayout *b, const int64_t *strides) {
    if (a->rank != b->rank)
        return false;
    S next = 1;
    for (S j = a->rank; j-- > 0;) {
        if (a->labels[j] != b->labels[j] || a->dims[j] != b->dims[j] ||
            (strides && (S)strides[j] != next && a->dims[j] != 1))
            return false;
        next *= a->dims[j];
    }
    return true;
}

// The adjoint exchanges reduction with broadcast and diagonal extraction with scatter.
static void rc_build_map(RCMap *map, const RCLayout *src, const int64_t *strides,
                         const RCLayout *dst) {
    RCIndex *take = &map->take, *sum = &map->sum;
    map->identity = rc_same(src, dst, strides);
    map->diagonal = false;
    take->count = dst->size;
    take->rank = dst->rank;
    sum->count = 1;
    sum->rank = 0;
    for (S j = 0; j < dst->rank; ++j) {
        take->dims[j] = dst->dims[j];
        take->stride[j] = 0;
        map->repeat[j] = rc_axis(dst, dst->labels[j]);
        map->diagonal |= (S)map->repeat[j] != j;
    }
    S dense = 1;
    for (S j = src->rank; j-- > 0;) {
        S step = strides ? (S)strides[j] : dense;
        dense *= src->dims[j];
        if (src->dims[j] == 1)
            continue;
        int v = src->labels[j], a = rc_axis(dst, v);
        if (a >= 0 && dst->dims[a] > 1) {
            take->stride[a] += step;
        } else if (rc_axis(src, v) == (int)j) {
            S stride = step;
            S pitch = 1;
            for (S q = src->rank; q-- > j + 1;) {
                if (src->labels[q] == v)
                    stride += strides ? (S)strides[q] : pitch;
                pitch *= src->dims[q];
            }
            sum->dims[sum->rank] = src->dims[j];
            sum->stride[sum->rank++] = stride;
            sum->count *= src->dims[j];
        }
    }
    if (map->diagonal)
        return;
    // Keep diagonal axes separate for reverse scatter.
    S rank = 0;
    for (S j = 0; j < take->rank; ++j) {
        S d = take->dims[j], pitch = take->stride[j];
        if (d == 1)
            continue;
        if (rank && take->stride[rank - 1] == pitch * d) {
            take->dims[rank - 1] *= d;
            take->stride[rank - 1] = pitch;
        } else {
            take->dims[rank] = d;
            take->stride[rank++] = pitch;
        }
    }
    take->rank = rank;
}

// Mixed-radix indexing requires division only at lane boundaries.
static void rc_copy(S unit, const RCIndex *take, const byte *in, byte *out, bool conjugate, S start,
                    S end) {
    if (start == end)
        return;
    S last = take->rank - 1, inner = take->dims[last], stride = take->stride[last];
    S pos[RC_RANK], offset = 0, row = start / inner;
    for (S j = last; j-- > 0;) {
        pos[j] = row % take->dims[j];
        row /= take->dims[j];
        offset += pos[j] * take->stride[j];
    }
    S skip = start % inner;
    while (start < end) {
        S len = inner - skip;
        if (len > end - start)
            len = end - start;
        S src = offset + skip * stride;
        if (stride == 1 && !conjugate)
            memcpy(out + start * unit, in + src * unit, len * unit);
        else if (unit == 8) {
            for (S t = 0; t < len; ++t)
                ((double *)out)[start + t] = ((const double *)in)[src + t * stride];
        } else if (conjugate) {
            for (S t = 0; t < len; ++t)
                ((Z *)out)[start + t] = conj(((const Z *)in)[src + t * stride]);
        } else {
            for (S t = 0; t < len; ++t)
                ((Z *)out)[start + t] = ((const Z *)in)[src + t * stride];
        }
        start += len;
        skip = 0;
        for (S j = last; j-- > 0;) {
            if (++pos[j] < take->dims[j]) {
                offset += take->stride[j];
                break;
            }
            offset -= (take->dims[j] - 1) * take->stride[j];
            pos[j] = 0;
        }
    }
}

static void rc_map(Pool *p, S lane, S unit, const RCMap *map, const byte *in, byte *out,
                   bool conjugate) {
    const RCIndex *take = &map->take, *sum = &map->sum;
    S start = partition(take->count, lane, p->active);
    S end = partition(take->count, lane + 1, p->active);
    if (!map->diagonal && sum->count == 1 && take->rank) {
        rc_copy(unit, take, in, out, conjugate, start, end);
        return;
    }
    for (S i = start; i < end; ++i) {
        if (map->diagonal) {
            S cursor = i, coords[RC_RANK];
            for (S j = take->rank; j-- > 0;) {
                coords[j] = cursor % take->dims[j];
                cursor /= take->dims[j];
            }
            bool zero = false;
            for (S j = 0; j < take->rank; ++j)
                zero |= coords[j] != coords[map->repeat[j]];
            if (zero) {
                memset(out + i * unit, 0, unit);
                continue;
            }
        }
        S base = rc_offset(take, i);
        if (unit == 8) {
            double v = 0;
            for (S t = 0; t < sum->count; ++t)
                v += ((const double *)in)[base + rc_offset(sum, t)];
            ((double *)out)[i] = v;
        } else {
            Z v = 0;
            for (S t = 0; t < sum->count; ++t)
                v += ((const Z *)in)[base + rc_offset(sum, t)];
            ((Z *)out)[i] = conjugate ? conj(v) : v;
        }
    }
}

// Fixed tiles and K splits preserve BLAS rounding across lane counts.
enum { RC_DEPTH = 1024 };
static S rc_parts(S b, S m, S n, S k) {
    const S rows = m <= 384 ? 16 : 32;
    S tiles = b * ((m - 1) / rows + 1) * ((n - 1) / 512 + 1);
    return tiles < 8 ? (k - 1) / RC_DEPTH + 1 : 1;
}
static S rc_partial_bytes(S b, S m, S n, S k, S unit) {
    S parts = rc_parts(b, m, n, k);
    return parts > 1 ? parts * b * m * n * unit : 0;
}

static void rc_gemm(Pool *p, S lane, S unit, S batches, S m, S n, S k, int ta, int tb,
                    const byte *a, const byte *b, byte *c, byte *partials) {
    const S rows = m <= 384 ? 16 : 32, width = 512;
    const S cols = (n - 1) / width + 1, tiles = ((m - 1) / rows + 1) * cols;
    const S lda = ta == 111 ? k : m, ldb = tb == 111 ? n : k;
    static const double one[] = {1, 0}, zero[] = {0, 0};
    const S parts = rc_parts(batches, m, n, k), size = batches * m * n;
    for (S task = lane; task < batches * tiles * parts; task += p->active) {
        S t = task / parts, part = task % parts;
        S h = t / tiles, i = (t % tiles) / cols * rows, j = (t % cols) * width;
        S nr = m - i < rows ? m - i : rows, nc = n - j < width ? n - j : width;
        S lo = part * RC_DEPTH, depth = k - lo;
        if (parts > 1 && depth > RC_DEPTH)
            depth = RC_DEPTH;
        const byte *x = a + unit * (h * m * k + (ta == 111 ? i * k + lo : lo * m + i));
        const byte *y = b + unit * (h * k * n + (tb == 111 ? lo * n + j : j * k + lo));
        byte *z = (parts > 1 ? partials : c) + unit * (part * size + h * m * n + i * n + j);
        if (unit == 8)
            p->real(101, ta, tb, nr, nc, depth, 1, (const void *)x, lda, (const void *)y, ldb, 0,
                    (void *)z, n);
        else
            p->imag(101, ta, tb, nr, nc, depth, one, x, lda, y, ldb, zero, z, n);
    }
    if (parts == 1)
        return;
    synchronize(p);
    S first = partition(size, lane, p->active), last = partition(size, lane + 1, p->active);
    memcpy(c + first * unit, partials + first * unit, (last - first) * unit);
    for (S t = 1; t < parts; ++t)
        for (S i = first * unit / 8; i < last * unit / 8; ++i)
            ((double *)c)[i] += ((const double *)partials)[t * size * unit / 8 + i];
    // Both child adjoints reuse scratch without an extra outer barrier.
    synchronize(p);
}

typedef struct {
    byte *value, *packed, *grad, *adjoint;
    const RCMap *pack, *unpack;
    bool conj_in, conj_out, need_forward;
} RCData;
typedef struct rc_invocation {
    const RCEinsumPlan *plan;
    RCData slot[RC_SLOTS];
    const int64_t *const *strides;
    const int64_t *seed_strides;
    byte *partials;
    double flops;
    RCMask active;
    bool backward;
    int trans;
} RCInvocation;

// Reverse mode reuses packed siblings without transposing them.
static void rc_run(Pool *p, S id) {
    RCInvocation *v = p->vjp_inv;
    const RCEinsumPlan *q = v->plan;
    const S root = 2 * q->count - 2, u = q->unit;
    for (S i = 0; i <= root; ++i) {
        const RCSlot *s = q->slot + i;
        RCData *x = v->slot + i;
        if (!x->need_forward)
            continue;
        if (i >= q->count) {
            synchronize(p);
            rc_gemm(p, id, u, s->b, s->m, s->n, s->k, 111, 111, v->slot[s->left].packed,
                    v->slot[s->right].packed, x->value, v->partials);
            if (x->value != x->packed)
                synchronize(p);
        }
        if (x->value != x->packed)
            rc_map(p, id, u, x->pack, x->value, x->packed, x->conj_in);
    }
    if (!v->backward)
        return;
    for (S i = root + 1; i-- > 0;) {
        const RCSlot *s = q->slot + i;
        RCData *x = v->slot + i;
        if (!(s->leaves & v->active))
            continue;
        if (x->grad != x->adjoint) {
            if (i != root)
                synchronize(p);
            rc_map(p, id, u, x->unpack, x->adjoint, x->grad, x->conj_out);
        }
        if (i < q->count)
            continue;
        synchronize(p);
        RCData *l = v->slot + s->left, *r = v->slot + s->right;
        if (l->adjoint)
            rc_gemm(p, id, u, s->b, s->m, s->k, s->n, 111, v->trans, x->grad, r->packed, l->adjoint,
                    v->partials);
        if (r->adjoint)
            rc_gemm(p, id, u, s->b, s->k, s->n, s->m, v->trans, 111, l->packed, x->grad, r->adjoint,
                    v->partials);
    }
}

typedef struct {
    byte *base;
    S bytes;
    bool failed;
} RCArena;

static byte *rc_reserve(RCArena *a, S size) {
    S offset = a->bytes;
    S padded = (size + 63) & ~(S)63;
    if (padded > (S)PTRDIFF_MAX - offset) {
        a->failed = true;
        return NULL;
    }
    a->bytes += padded;
    return a->base ? a->base + offset : NULL;
}

static const RCMap *rc_view(RCArena *a, const RCMap *map, const RCLayout *src, const int64_t *steps,
                            const RCLayout *dst) {
    if (!steps || rc_same(src, src, steps))
        return map;
    RCMap *dynamic = (RCMap *)rc_reserve(a, sizeof(RCMap));
    if (dynamic)
        rc_build_map(dynamic, src, steps, dst);
    return dynamic;
}

static S rc_prepare(RCInvocation *v, const void *const *inputs, RCMask override, const void *dy,
                    void *const *outputs, byte *base) {
    const RCEinsumPlan *q = v->plan;
    const S root = 2 * q->count - 2, u = q->unit;
    RCArena a = {.base = base};
    if (!v->backward)
        v->slot[root].need_forward = true;
    for (S i = root + 1; i-- > q->count;) {
        const RCSlot *s = q->slot + i;
        v->slot[s->left].need_forward =
            v->slot[i].need_forward || (q->slot[s->right].leaves & v->active);
        v->slot[s->right].need_forward =
            v->slot[i].need_forward || (q->slot[s->left].leaves & v->active);
    }
    S grad = 0, partial = 0;
    v->flops = 0;
    for (S i = 0; i <= root; ++i) {
        const RCSlot *s = q->slot + i;
        RCData *x = v->slot + i;
        bool leaf = i < q->count;
        if (!leaf) {
            S b = s->b, m = s->m, n = s->n, k = s->k;
            bool left = (q->slot[s->left].leaves & v->active) != 0;
            bool right = (q->slot[s->right].leaves & v->active) != 0;
            v->flops += (u == 8 ? 2. : 8.) * b * m * n * k * (x->need_forward + left + right);
            S bytes = x->need_forward ? rc_partial_bytes(b, m, n, k, u) : 0;
            if (bytes > partial)
                partial = bytes;
            bytes = left ? rc_partial_bytes(b, m, k, n, u) : 0;
            if (bytes > partial)
                partial = bytes;
            bytes = right ? rc_partial_bytes(b, k, n, m, u) : 0;
            if (bytes > partial)
                partial = bytes;
        }
        if (x->need_forward) {
            x->conj_in = leaf && u == 16 && ((q->conjugate ^ override) & RC_BIT(i));
            x->pack = rc_view(&a, &s->pack, &s->native, leaf && v->strides ? v->strides[i] : NULL,
                              &s->packed);
            bool direct = !x->conj_in && x->pack && x->pack->identity;
            if (leaf)
                x->value = (byte *)inputs[i];
            else if (direct && i == root)
                x->value = outputs[0];
            else
                x->value = rc_reserve(&a, s->native.size * u);
            x->packed = i == root ? outputs[0]
                        : direct  ? x->value
                                  : rc_reserve(&a, s->packed.size * u);
        }
        if (!(s->leaves & v->active))
            continue;
        // Lazy conjugation affects storage interpretation, but gradients target logical operands.
        x->conj_out = leaf && u == 16 && (q->conjugate & RC_BIT(i));
        x->unpack =
            rc_view(&a, &s->unpack, &s->packed, i == root ? v->seed_strides : NULL, &s->native);
        bool direct = !x->conj_out && x->unpack && x->unpack->identity;
        if (leaf)
            x->grad = outputs[grad++];
        else if (direct && i == root)
            x->grad = (byte *)dy;
        else
            x->grad = rc_reserve(&a, s->native.size * u);
        x->adjoint = i == root ? (byte *)dy : direct ? x->grad : rc_reserve(&a, s->packed.size * u);
    }
    v->partials = partial ? rc_reserve(&a, partial) : NULL;
    return a.failed ? SIZE_MAX : a.bytes;
}

typedef struct {
    uintptr_t lo, hi;
} RCSpan;

static bool rc_span(const RCLayout *x, S unit, const void *ptr, const int64_t *stride,
                    RCSpan *span) {
    uintptr_t addr = (uintptr_t)ptr;
    if (!addr || addr % _Alignof(double))
        return false;
    S n = x->size;
    if (stride) {
        n = 1;
        for (S i = 0; i < x->rank; ++i) {
            S dim = x->dims[i] - 1;
            if (stride[i] < 0 || (dim && (S)stride[i] > (PTRDIFF_MAX / unit - n) / dim))
                return false;
            n += dim * stride[i];
        }
    }
    if (addr > UINTPTR_MAX - n * unit)
        return false;
    *span = (RCSpan){addr, addr + n * unit};
    return true;
}
static bool rc_overlap(RCSpan a, RCSpan b) {
    return a.lo < b.hi && b.lo < a.hi;
}

typedef struct {
    uint64_t count;
    S length;
    uintptr_t ptrs[RC_PTRS];
} RCTrace;
static RCTrace rc_traces[2];

int rc_last_trace(int backward, uint64_t *count, uintptr_t *out, S cap) {
    if ((backward != 0 && backward != 1) || !count || (!out && cap))
        return -1;
    pthread_mutex_lock(&rc_trace_lock);
    RCTrace *trace = rc_traces + backward;
    S len = cap < trace->length ? cap : trace->length;
    *count = trace->count;
    if (len)
        memcpy(out, trace->ptrs, len * sizeof(*out));
    pthread_mutex_unlock(&rc_trace_lock);
    return (int)len;
}

static int rc_execute(uint64_t id, int backward, int sigma, RCMask mask, S n,
                      const void *const *inputs, const int64_t *const *strides, RCMask override,
                      const void *dy, const int64_t *dy_steps, S nout, void *const *outputs) {
    RCEinsumPlan *q = rc_plan_acquire(id);
    if (!q)
        return -2;
    if (q->owner_pid != getpid()) {
        rc_plan_release(q);
        return -7;
    }
    int result = -1;
    if (n != q->count || !inputs || (!outputs && nout) || (mask & ~q->active) ||
        (override & ~rc_all(n)) || (sigma != 0 && sigma != 1))
        goto finish;
    RCSpan spans[RC_PTRS];
    const RCLayout *y = &q->slot[2 * n - 2].packed;
    S count = 0;
    for (S i = 0; i < n; ++i)
        if (!rc_span(&q->slot[i].native, q->unit, inputs[i], strides ? strides[i] : NULL,
                     &spans[count++]))
            goto finish;
    if (backward && !rc_span(y, q->unit, dy, dy_steps, &spans[count++]))
        goto finish;
    S produced = 0;
    for (S i = 0; i < n; ++i) {
        if (backward ? !(mask & RC_BIT(i)) : i != 0)
            continue;
        if (produced >= nout || !rc_span(backward ? &q->slot[i].native : y, q->unit,
                                         outputs[produced++], NULL, &spans[count]))
            goto finish;
        for (S j = 0; j < count; ++j)
            if (rc_overlap(spans[j], spans[count]))
                goto finish;
        ++count;
    }
    if (produced != nout)
        goto finish;
    Pool *p = rc_pool_acquire(q->pool_id);
    if (!p) {
        result = -3;
        goto finish;
    }
    RCInvocation inv = {.plan = q,
                        .strides = strides,
                        .seed_strides = dy_steps,
                        .active = mask,
                        .backward = backward,
                        .trans = rc_trans(q->unit, sigma)};
    S need = rc_prepare(&inv, inputs, override, dy, outputs, NULL);
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    if (p->vjp_scratch) {
        uintptr_t addr = (uintptr_t)p->vjp_scratch;
        RCSpan scratch = {addr, addr + p->vjp_scratch_cap};
        for (S i = 0; i < count; ++i)
            if (rc_overlap(spans[i], scratch))
                goto unlock;
    }
    if (need > p->vjp_scratch_cap) {
        void *buf;
        if (need == SIZE_MAX || posix_memalign(&buf, 64, need)) {
            result = -6;
            goto unlock;
        }
        free(p->vjp_scratch);
        p->vjp_scratch = buf;
        p->vjp_scratch_cap = need;
    }
    rc_prepare(&inv, inputs, override, dy, outputs, p->vjp_scratch);
    p->vjp_inv = &inv;
    p->vector.kind = VJP_RUN;
    if (inv.flops < 250000.) {
        p->active = 1;
        rc_run(p, 0);
    } else {
        S lanes = inv.flops < 1000000. ? 2 : inv.flops < 4000000. ? 4 : p->count;
        dispatch_locked(p, lanes < p->count ? lanes : p->count);
    }
    p->vector.kind = CONTRACT;
    p->vjp_inv = NULL;
    const char *env = getenv("RENOCORE_TRACE_PTRS");
    if (env && env[0] == '1') {
        pthread_mutex_lock(&rc_trace_lock);
        RCTrace *trace = rc_traces + backward;
        ++trace->count;
        trace->length = count;
        for (S i = 0; i < count; ++i)
            trace->ptrs[i] = spans[i].lo;
        pthread_mutex_unlock(&rc_trace_lock);
    }
    result = 0;
unlock:
    pthread_mutex_unlock(&p->lock);
    pthread_mutex_unlock(&p->submit);
    rc_pool_release(p);
finish:
    rc_plan_release(q);
    return result;
}

int rc_execute_forward(uint64_t id, S n, const void *const *x, const int64_t *const *strides,
                       RCMask override, void *y) {
    return rc_execute(id, 0, 0, 0, n, x, strides, override, NULL, NULL, 1, &y);
}
int rc_execute_backward(uint64_t id, int sigma, RCMask mask, S n, const void *const *x,
                        const int64_t *const *strides, RCMask override, const void *dy,
                        const int64_t *dy_steps, S nout, void *const *dx) {
    return rc_execute(id, 1, sigma, mask, n, x, strides, override, dy, dy_steps, nout, dx);
}
