#define _GNU_SOURCE
#include <sched.h>
#include <stdatomic.h>
#include <time.h>
#include <stdint.h>
#include <stdlib.h>
#include <pthread.h>
#include <limits.h>
typedef int I;
typedef size_t S;
typedef unsigned char byte;
#define PREFIX I, I, I, I, I, I
typedef void (*DG)(PREFIX, double, const double *, I, const double *, I, double, double *, I);
typedef void (*ZG)(PREFIX, const void *, const void *, I, const void *, I, const void *, void *, I);
#include <unistd.h>
#include <math.h>
#include <string.h>
#include <complex.h>
enum { KMAX = 64 };
typedef struct pool Pool;
typedef struct {
    Pool *p;
    S id;
    pthread_t th;
    pthread_cond_t wake;
    int cpu;
    union {
        double complex dots[KMAX];
        double real_dots[KMAX];
    };
} Lane;
typedef struct {
    S n, a, b, c, d, e, f, g, tile, stride, unit;
    byte *x, *y, *m, *r, *out, *scratch, *second;
    S i, j, o, h, mid, batch;
} Job;
enum job_kind {
    CONTRACT,
    INSTALL,
    PROJECT,
    PAIR,
    RESIDUAL,
    CONDITION,
    MGS,
    NORMALIZE,
    SCALE,
    INSTALL_PROJECT,
    PAIR_RESIDUAL,
    TRIAL,
    PROBE,
    PLAN,
    BLOCK_TAPE,
    BLOCK_LAPACK,
    VJP_RUN
};
typedef struct {
    S kind, size, rows, roots, unit;
    void *x, *y, *z, *w, *v, *partial;
    double scalar, norm;
    void *res;
    double *energies, *norms;
    double lindep;
} Vector;
struct pool {
    Vector vector;
    struct program *program;
    S active, capacity;
    pid_t owner_pid;
    DG real;
    ZG imag;
    // The submission mutex spans waits that release the worker lock.
    pthread_mutex_t lock, submit;
    byte *vjp_scratch;
    S vjp_scratch_cap;
    struct rc_invocation *vjp_inv;
    uint64_t pool_id;
    S ffi_users;
    Pool *next_pool;
    pthread_cond_t start, done;
    S count, remaining, spinning;
    uint64_t spin_ns;
    atomic_size_t epoch;
    atomic_int parking;
    // Change the barrier width only between dispatches.
    atomic_size_t arrived, generation, barrier_waiters;
    int stop;
    Job job;
    Lane lanes[];
};
static inline void mul_stride(Pool *p, S u, S m, S n, S k, byte *x, byte *y, byte *z, S ld) {
    static const double one[] = {1, 0}, zero[] = {0, 0};
    if (u == 8)
        p->real(101, 111, 111, m, n, k, 1, (void *)x, k, (void *)y, ld, 0, (void *)z, ld);
    else
        p->imag(101, 111, 111, m, n, k, one, x, k, y, ld, zero, z, ld);
}
static inline void mul(Pool *p, S u, S m, S n, S k, byte *x, byte *y, byte *z) {
    mul_stride(p, u, m, n, k, x, y, z, n);
}
static inline void run_rows(Pool *p, S id, Job j, S first) {
    S u = j.unit, ac = j.a * j.c, ef = j.e * j.f;
    byte *v = j.scratch + id * j.stride;
    byte *w = v + u * j.tile * (j.second && ef > ac ? ef : ac) * j.d;
    for (S i = first * j.tile; i < j.n; i += p->active * j.tile) {
        S h = j.n - i < j.tile ? j.n - i : j.tile;
        mul(p, u, h * j.a, j.c * j.d, j.b, j.x + i * u * j.a * j.b, j.y, v);
        if (!j.m) {
            mul(p, u, h, j.g, j.a * j.d, v, j.r, j.out + i * u * j.g);
            continue;
        }
        if (j.second) {
            S inner = j.mid * j.j * j.d;
            // Write backwards to avoid overwriting unread rows.
            for (S t = 0; t < h; t++) {
                S l = ef > ac ? h - 1 - t : t;
                mul(p, u, j.o * j.mid, j.j * j.d, j.a * j.i, j.m, v + l * u * ac * j.d,
                    w + l * u * j.o * inner);
                for (S q = 0; q < j.o; q++)
                    mul(p, u, j.h * j.f, j.d, j.mid * j.j, j.second, w + u * (l * j.o + q) * inner,
                        v + u * (l * j.o + q) * j.h * j.f * j.d);
            }
            mul(p, u, h * j.e, j.g, j.f * j.d, v, j.r, j.out + i * u * j.e * j.g);
            continue;
        }
        for (S l = 0; l < h; l++)
            mul(p, u, ef, j.d, ac, j.m, v + l * u * ac * j.d, w + l * u * ef * j.d);
        mul(p, u, h * j.e, j.g, j.f * j.d, w, j.r, j.out + i * u * j.e * j.g);
    }
}
static inline void run_job(Pool *p, S id, Job j) {
    if (j.batch == 1) {
        run_rows(p, id, j, id);
        return;
    }
    // Keep each tile within one batch, advancing only y and out.
    S tiles = (j.n + j.tile - 1) / j.tile;
    for (S b = 0; b < j.batch; b++) {
        S first = (id + p->active - (b * tiles) % p->active) % p->active;
        run_rows(p, id, j, first);
        j.y += j.unit * j.b * j.c * j.d;
        j.out += j.unit * j.n * j.e * j.g;
    }
}
static void run(Pool *p, S id) {
    run_job(p, id, p->job);
}
static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static inline void relax_cpu(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}
static void synchronize(Pool *p) {
    if (p->active == 1)
        return;
    S gen = atomic_load(&p->generation);
    if (atomic_fetch_add(&p->arrived, 1) + 1 == p->active) {
        atomic_store(&p->arrived, 0);
        // The last lane sees the waiter or the waiter sees the new generation.
        atomic_fetch_add_explicit(&p->generation, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&p->barrier_waiters, memory_order_seq_cst)) {
            pthread_mutex_lock(&p->lock);
            pthread_cond_broadcast(&p->start);
            pthread_mutex_unlock(&p->lock);
        }
        return;
    }
    uint64_t until = now_ns() + p->spin_ns;
    while (now_ns() < until) {
        for (int i = 0; i < 16; i++) {
            if (atomic_load(&p->generation) != gen)
                return;
            relax_cpu();
        }
    }
    atomic_fetch_add_explicit(&p->barrier_waiters, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->generation, memory_order_seq_cst) == gen) {
        pthread_mutex_lock(&p->lock);
        while (atomic_load_explicit(&p->generation, memory_order_seq_cst) == gen)
            pthread_cond_wait(&p->start, &p->lock);
        pthread_mutex_unlock(&p->lock);
    }
    atomic_fetch_sub_explicit(&p->barrier_waiters, 1, memory_order_seq_cst);
}
#define T double
#define REAL(x) (x)
#define CONJ(x) (x)
#define SCALE_FACTOR(s, im) (s)
#define KERNEL real_vector
#include "vector.inc"
#define T double complex
#define REAL creal
#define CONJ conj
#define SCALE_FACTOR(s, im) CMPLX((s), (im))
#define KERNEL complex_vector
#include "vector.inc"
#include "plan.inc"
static void dispatch_locked(Pool *, S);
#include "block.inc"
#include "vjp.inc"
#define T double
#define REAL(x) (x)
#define CONJ(x) (x)
#define KERNEL real_jacobi
#include "jacobi.inc"
#define T double complex
#define REAL creal
#define CONJ conj
#define KERNEL complex_jacobi
#include "jacobi.inc"

static void *worker(void *arg) {
    Lane *l = arg;
    Pool *p = l->p;
    S seen = 0;
    pthread_mutex_lock(&p->lock);
    for (;;) {
        while (!p->stop && (seen == p->epoch || l->id >= p->active))
            pthread_cond_wait(&l->wake, &p->lock);
        if (p->stop)
            break;
        seen = p->epoch;
        pthread_mutex_unlock(&p->lock);
        if (!p->vector.kind)
            run(p, l->id);
        else if (p->vector.kind == VJP_RUN)
            rc_run(p, l->id);
        else if (p->vector.kind == PLAN)
            run_program(p, l->id);
        else if (p->vector.kind == BLOCK_TAPE) block_run(p);
        else if (p->vector.kind == BLOCK_LAPACK) block_factor(p, l->id);
        else if (p->vector.kind == PROBE) {
            S repeats = p->vector.rows;
            if (repeats) {
                synchronize(p);
                uint64_t start = now_ns();
                for (S j = 0; j < repeats; j++)
                    synchronize(p);
                if (!l->id)
                    p->vector.scalar = (now_ns() - start) / (1000.0 * repeats);
            }
        } else if ((p->vector.kind == CONDITION || p->vector.kind == TRIAL) && p->vector.energies) {
            if (p->vector.unit == 8)
                real_jacobi(p, l->id);
            else
                complex_jacobi(p, l->id);
        } else if (p->vector.unit == 8)
            real_vector(p, l->id);
        else
            complex_vector(p, l->id);
        pthread_mutex_lock(&p->lock);
        if (!--p->remaining)
            pthread_cond_signal(&p->done);
        if (!p->spin_ns)
            continue;
        ++p->spinning;
        pthread_mutex_unlock(&p->lock);
        uint64_t until = now_ns() + p->spin_ns;
        do {
            if (atomic_load(&p->epoch) != seen || atomic_load(&p->parking))
                break;
            for (int i = 0; i < 8; i++)
                relax_cpu();
        } while (now_ns() < until);
        pthread_mutex_lock(&p->lock);
        if (!--p->spinning && atomic_load(&p->parking))
            pthread_cond_signal(&p->done);
    }
    pthread_mutex_unlock(&p->lock);
    return NULL;
}
// The caller holds the dispatch lock until all idle workers sleep.
void park_pool(Pool *p) {
    if (!p || p->owner_pid != getpid())
        return;
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    atomic_store(&p->parking, 1);
    while (p->spinning)
        pthread_cond_wait(&p->done, &p->lock);
    atomic_store(&p->parking, 0);
    pthread_mutex_unlock(&p->lock);
    pthread_mutex_unlock(&p->submit);
}
void release_pool(Pool *p) {
    if (!p || p->owner_pid != getpid())
        return;
    rc_pool_remove(p);
    pthread_mutex_lock(&p->lock);
    p->stop = 1;
    atomic_store(&p->parking, 1);
    for (S i = 0; i < p->count; i++)
        pthread_cond_signal(&p->lanes[i].wake);
    pthread_mutex_unlock(&p->lock);
    for (S i = 0; i < p->count; i++) {
        pthread_join(p->lanes[i].th, NULL);
        pthread_cond_destroy(&p->lanes[i].wake);
    }
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->start);
    pthread_mutex_destroy(&p->lock);
    pthread_mutex_destroy(&p->submit);
    free(p->vjp_scratch);
    free(p);
}
int cpu_set_size(void) {
    return CPU_SETSIZE;
}
Pool *create_pool(S n, DG real, ZG imag, const int *cpus, uint64_t spin_ns) {
    if (!n || n > 256 || !real || !imag || spin_ns > 5000000)
        return NULL;
    // Pin workers within the caller's affinity mask.
    cpu_set_t allowed;
    int unpinned = cpus && cpus[0] == -2;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) ||
        (S)CPU_COUNT(&allowed) < (unpinned ? 1 : n) || !rc_fork_ready())
        return NULL;
    if (cpus && !unpinned) {
        cpu_set_t remaining = allowed;
        for (S i = 0; i < n; i++) {
            int id = cpus[i];
            if (id < 0 || id >= CPU_SETSIZE || !CPU_ISSET(id, &remaining))
                return NULL;
            CPU_CLR(id, &remaining);
        }
    }
    Pool *p = calloc(1, sizeof(Pool) + n * sizeof(Lane));
    if (!p)
        return NULL;
    atomic_init(&p->epoch, 0);
    atomic_init(&p->parking, 0);
    atomic_init(&p->arrived, 0);
    atomic_init(&p->generation, 0);
    atomic_init(&p->barrier_waiters, 0);
    p->real = real;
    p->imag = imag;
    p->count = p->capacity = n;
    p->owner_pid = getpid();
    p->spin_ns = spin_ns;
    if (pthread_mutex_init(&p->lock, NULL))
        goto fail;
    if (pthread_mutex_init(&p->submit, NULL))
        goto lock;
    if (pthread_cond_init(&p->start, NULL))
        goto mutex;
    if (pthread_cond_init(&p->done, NULL))
        goto start;
    rc_cpu_assign(p, allowed, unpinned ? NULL : cpus, !unpinned);
    for (S i = 0; i < n; i++) {
        Lane *l = &p->lanes[i];
        l->id = i;
        l->p = p;
        pthread_attr_t attr;
        if (pthread_cond_init(&l->wake, NULL)) {
            p->count = i;
            release_pool(p);
            return NULL;
        }
        int rc = pthread_attr_init(&attr);
        if (!rc) {
            if (l->cpu >= 0) {
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(l->cpu, &one);
                rc = pthread_attr_setaffinity_np(&attr, sizeof(one), &one);
            }
            if (!rc)
                rc = pthread_create(&l->th, &attr, worker, l);
            pthread_attr_destroy(&attr);
        }
        if (rc) {
            pthread_cond_destroy(&l->wake);
            p->count = i;
            release_pool(p);
            return NULL;
        }
    }
    rc_pool_add(p);
    return p;
start:
    pthread_cond_destroy(&p->start);
mutex:
    pthread_mutex_destroy(&p->submit);
lock:
    pthread_mutex_destroy(&p->lock);
fail:
    free(p);
    return NULL;
}
static void dispatch_locked(Pool *p, S lanes) {
    p->remaining = p->active = lanes;
    ++p->epoch;
    for (S i = 0; i < lanes; i++)
        pthread_cond_signal(&p->lanes[i].wake);
    while (p->remaining)
        pthread_cond_wait(&p->done, &p->lock);
}

// Mean dispatch and lane-zero barrier times in microseconds.
void probe_pool(Pool *p, S repeats, double *dispatch, double *barrier) {
    if (!p || p->owner_pid != getpid())
        return;
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    p->vector.kind = PROBE;
    p->vector.rows = 0;
    dispatch_locked(p, p->count);
    uint64_t start = now_ns();
    for (S i = 0; i < repeats; i++)
        dispatch_locked(p, p->count);
    *dispatch = (now_ns() - start) / (1000.0 * repeats);
    *barrier = 0;
    if (p->count > 1) {
        p->vector.rows = repeats;
        dispatch_locked(p, p->count);
        *barrier = p->vector.scalar;
    }
    p->vector.kind = CONTRACT;
    pthread_mutex_unlock(&p->lock);
    pthread_mutex_unlock(&p->submit);
}

int execute_batch(Pool *p, const S *q, byte *x, byte *y, byte *m, byte *r, byte *out, byte *scratch,
                  byte *second, S batch) {
    if (!p || !q || !x || !y || !m || !r || !out || !scratch)
        return -1;
    if (p->owner_pid != getpid())
        return -7;
    for (int i = 0; i < 9; i++)
        if (!q[i] || q[i] > INT_MAX)
            return -2;
    Job j = {q[0], q[1], q[2], q[3], q[4],    q[5],   q[6],  q[7],  q[8],  q[9],  q[10], x,
             y,    m,    r,    out,  scratch, second, q[12], q[13], q[14], q[15], q[16], batch};
    if (!q[11] || q[11] > p->count)
        return -4;
    if (second) {
        for (int t = 12; t < 17; t++)
            if (!q[t] || q[t] > INT_MAX)
                return -4;
        if (j.i * j.j != j.c || j.o * j.h != j.e || j.o * j.mid > INT_MAX ||
            j.mid * j.j > INT_MAX || j.o * j.mid * j.j > INT_MAX)
            return -4;
    }
    if ((j.unit != 8 && j.unit != 16) || j.tile > j.n || j.tile * j.a > INT_MAX ||
        j.tile * j.e > INT_MAX || j.a * j.c > INT_MAX || j.e * j.f > INT_MAX ||
        j.c * j.d > INT_MAX || j.f * j.d > INT_MAX ||
        j.stride / j.unit / j.tile / j.d <
            (second ? (j.a * j.c > j.e * j.f ? j.a * j.c : j.e * j.f) + j.o * j.mid * j.j
                    : j.a * j.c + j.e * j.f) ||
        j.stride > PTRDIFF_MAX / p->count)
        return -3;
    if (!batch || batch > INT_MAX || batch > PTRDIFF_MAX / j.unit / j.b / j.c / j.d ||
        batch > PTRDIFF_MAX / j.unit / j.n / j.e / j.g)
        return -3;
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    p->job = j;
    dispatch_locked(p, q[11]);
    p->job = (Job){0};
    pthread_mutex_unlock(&p->lock);
    pthread_mutex_unlock(&p->submit);
    return 0;
}

int execute_job(Pool *p, const S *q, byte *x, byte *y, byte *m, byte *r, byte *out, byte *scratch,
                byte *second) {
    return execute_batch(p, q, x, y, m, r, out, scratch, second, 1);
}

int execute_vector(Pool *p, S kind, S n, S k, S roots, S lanes, S unit, double scalar, void *x,
                   void *y, void *z, void *w, void *v, void *partial, double *norm, void *res,
                   double *energies, double *norms, double lindep) {
    if (!p || !x || !y || !z || !w || !v || !partial || !norm || kind < 1 || kind > TRIAL ||
        (kind == PAIR_RESIDUAL && (!res || !energies || !norms)) || !n || !k || !roots || !lanes ||
        lanes > n || lanes > p->count || (unit != 8 && unit != 16) || n > INT_MAX || k > INT_MAX ||
        roots > INT_MAX || n > PTRDIFF_MAX / unit / k || n > PTRDIFF_MAX / unit / roots ||
        k > PTRDIFF_MAX / unit / roots)
        return -1;
    if (p->owner_pid != getpid())
        return -7;
    if (((kind == TRIAL || kind == CONDITION) && !isfinite(scalar)) ||
        (kind == TRIAL && (!isfinite(lindep) || lindep < 0)) ||
        (kind == NORMALIZE && (!isfinite(scalar) || scalar < 0)))
        return -4;
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    Vector *j = &p->vector;
    j->res = res;
    j->energies = energies;
    j->norms = norms;
    j->lindep = lindep;
    j->kind = kind;
    j->size = n;
    j->rows = k;
    j->roots = roots;
    j->unit = unit;
    j->scalar = scalar;
    j->norm = 0;
    j->x = x;
    j->y = y;
    j->z = z;
    j->w = w;
    j->v = v;
    j->partial = partial;
    dispatch_locked(p, lanes);
    if (kind == PROJECT || kind == INSTALL_PROJECT) {
        // Sum partials in lane order outside the barrier.
        if (unit == 8) {
            double *a = partial;
            for (S t = 1; t < lanes; t++)
                for (S i = 0; i < k; i++)
                    a[i] += a[t * k + i];
        } else {
            double complex *a = partial;
            for (S t = 1; t < lanes; t++)
                for (S i = 0; i < k; i++)
                    a[i] += a[t * k + i];
        }
    }
    *norm = j->norm;
    j->kind = CONTRACT;
    if (kind == PAIR_RESIDUAL) {
        for (S r = 0; r < roots; r++) {
            double sum = 0;
            for (S t = 0; t < lanes; t++) {
                S i = r * lanes + t;
                sum += unit == 8 ? ((double *)partial)[i] : creal(((double complex *)partial)[i]);
            }
            norms[r] = sqrt(sum);
        }
    }
    pthread_mutex_unlock(&p->lock);
    pthread_mutex_unlock(&p->submit);
    if ((kind == TRIAL || kind == CONDITION || kind == NORMALIZE) && !isfinite(*norm))
        return -4;
    return 0;
}

int execute_plan(Pool *p, Job *chain, Product *steps, S count, S unit, byte *input, byte *output,
                 Operand *in_pack, Operand *result, S size, S limit, Z *basis, Stev stev,
                 double dt_real, double dt_imag, double tol) {
    if (!p || (!chain && (!steps || !count)) || !in_pack || !result || !output || !size || (unit != 8 && unit != 16))
        return -1;
    if (p->owner_pid != getpid())
        return -7;
    if (limit && ((unit == 8 && dt_imag != 0) || !input || !basis || !stev || limit > KMAX || !(tol > 0)))
        return -1;
    Program program = {.chain = chain, .steps = steps, .count = count, .unit = unit, .input = input,
                       .output = output, .in_pack = *in_pack, .result = *result, .size = size, .limit = limit,
                       .basis = basis, .stev = stev, .dt_real = dt_real, .dt_imag = dt_imag,
                       .tol = tol};
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    p->vector.kind = PLAN;
    p->program = &program;
    dispatch_locked(p, p->count);
    p->program = NULL;
    p->vector.kind = CONTRACT;
    pthread_mutex_unlock(&p->lock);
    pthread_mutex_unlock(&p->submit);
    return program.status;
}

#include "capi.inc"
