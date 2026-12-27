// Offsets count elements. A temp index of SIZE_MAX selects lane-local X @ R scratch.
typedef struct {
    S x, left, right, temp;
    int m, n, k, l, ldx, ldy, ldl, ldr;
    byte tl, tr;
    double alpha[2];
} BlockTerm;
typedef struct {
    S begin, end, y;
    int row, rows;
    double cost;
} BlockTask;
typedef struct {
    BlockTerm *terms;
    BlockTask *first, *groups;
    S count, outputs, unit, workers, shared, stride;
} BlockProgram;
typedef struct {
    const BlockProgram *program;
    byte *x, *y, *left, *right, *work;
    atomic_size_t next, group, lane;
} BlockTape;

void free_block_program(BlockProgram *program) {
    if (!program)
        return;
    free(program->terms);
    free(program->first);
    free(program->groups);
    free(program);
}

static inline double complex block_scalar(byte *base, S offset, S unit, byte op) {
    if (unit == 8)
        return ((double *)base)[offset];
    double complex v = ((double complex *)base)[offset];
    return op >= 113 ? conj(v) : v;
}

static inline int block_normal(byte op) { return op == 111 || op == 114; }

// Transposed right factors give contiguous dot products for tiny untransposed left factors.
#define ROW_KERNEL(WIDTH)                                                                          \
    do {                                                                                           \
        S i = 0;                                                                                   \
        for (; i + 4 <= (S)m; i += 4) {                                                            \
            double v0[WIDTH] = {0}, v1[WIDTH] = {0}, v2[WIDTH] = {0}, v3[WIDTH] = {0};             \
            for (S k = 0; k < (S)inner; k++) {                                                     \
                const double *ai = a + i * ai_stride + k * ak_stride;                              \
                const double *bk = b + k * bk_stride;                                              \
                for (int j = 0; j < WIDTH; j++) {                                                  \
                    v0[j] += ai[0] * bk[j];                                                        \
                    v1[j] += ai[ai_stride] * bk[j];                                                \
                    v2[j] += ai[2 * ai_stride] * bk[j];                                            \
                    v3[j] += ai[3 * ai_stride] * bk[j];                                            \
                }                                                                                  \
            }                                                                                      \
            double *ci = c + i * ldc;                                                              \
            for (int j = 0; j < WIDTH; j++) {                                                      \
                ci[j] = alpha * v0[j] + (add ? ci[j] : 0.);                                        \
                ci[(S)ldc + j] = alpha * v1[j] + (add ? ci[(S)ldc + j] : 0.);                      \
                ci[2 * (S)ldc + j] = alpha * v2[j] + (add ? ci[2 * (S)ldc + j] : 0.);              \
                ci[3 * (S)ldc + j] = alpha * v3[j] + (add ? ci[3 * (S)ldc + j] : 0.);              \
            }                                                                                      \
        }                                                                                          \
        for (; i < (S)m; i++) {                                                                    \
            double sums[WIDTH] = {0};                                                              \
            const double *ai = a + i * ai_stride;                                                  \
            for (S k = 0; k < (S)inner; k++) {                                                     \
                double value = ai[k * ak_stride];                                                  \
                for (int j = 0; j < WIDTH; j++)                                                    \
                    sums[j] += value * b[k * bk_stride + (S)j * bj_stride];                        \
            }                                                                                      \
            for (int j = 0; j < WIDTH; j++)                                                        \
                c[i * ldc + j] = alpha * sums[j] + (add ? c[i * ldc + j] : 0.);                    \
        }                                                                                          \
    } while (0)

static void block_narrow(byte ta, byte tb, int m, int n, int inner, const double *a, int lda,
                         const double *b, int ldb, double *restrict c, int ldc, double alpha,
                         int add) {
    if (tb == 112) {
        S i = 0;
        if (ta == 111)
            for (; i + 4 <= (S)m; i += 4)
                for (S j = 0; j < (S)n; j++) {
                    double d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int k = 0; k < inner; k++) {
                        double val = b[j * ldb + k];
                        d0 += a[i * lda + k] * val;
                        d1 += a[(i + 1) * lda + k] * val;
                        d2 += a[(i + 2) * lda + k] * val;
                        d3 += a[(i + 3) * lda + k] * val;
                    }
                    c[i * ldc + j] = alpha * d0 + (add ? c[i * ldc + j] : 0.);
                    c[(i + 1) * ldc + j] = alpha * d1 + (add ? c[(i + 1) * ldc + j] : 0.);
                    c[(i + 2) * ldc + j] = alpha * d2 + (add ? c[(i + 2) * ldc + j] : 0.);
                    c[(i + 3) * ldc + j] = alpha * d3 + (add ? c[(i + 3) * ldc + j] : 0.);
                }
        for (; i < (S)m; i++)
            for (S j = 0; j < (S)n; j++) {
                double dot = 0;
                for (int k = 0; k < inner; k++)
                    dot += a[ta == 111 ? i * lda + k : (S)k * lda + i] * b[j * ldb + k];
                c[i * ldc + j] = alpha * dot + (add ? c[i * ldc + j] : 0.);
            }
        return;
    }
    S ai_stride = ta == 111 ? lda : 1, ak_stride = ta == 111 ? 1 : lda;
    S bk_stride = ldb, bj_stride = 1;
    switch (n) {
    case 1:
        ROW_KERNEL(1);
        break;
    case 2:
        ROW_KERNEL(2);
        break;
    case 3:
        ROW_KERNEL(3);
        break;
    case 4:
        ROW_KERNEL(4);
        break;
    case 5:
        ROW_KERNEL(5);
        break;
    case 6:
        ROW_KERNEL(6);
        break;
    case 7:
        ROW_KERNEL(7);
        break;
    case 8:
        ROW_KERNEL(8);
        break;
    case 9:
        ROW_KERNEL(9);
        break;
    case 10:
        ROW_KERNEL(10);
        break;
    case 11:
        ROW_KERNEL(11);
        break;
    case 12:
        ROW_KERNEL(12);
        break;
    case 13:
        ROW_KERNEL(13);
        break;
    case 14:
        ROW_KERNEL(14);
        break;
    case 15:
        ROW_KERNEL(15);
        break;
    case 16:
        ROW_KERNEL(16);
        break;
    }
}
#undef ROW_KERNEL

static inline void block_gemm(Pool *p, S u, byte ta, byte tb, int m, int n, int k, byte *a, int lda,
                              byte *b, int ldb, byte *c, int ldc, double complex alpha, int add) {
    if (u == 8) {
        if (n <= 16 && k <= 256 && (S)m * n * k <= 2048)
            block_narrow(ta, tb, m, n, k, (double *)a, lda, (double *)b, ldb, (double *)c, ldc,
                         creal(alpha), add);
        else
            p->real(101, ta, tb, m, n, k, creal(alpha), (void *)a, lda, (void *)b, ldb, add,
                    (void *)c, ldc);
    } else {
        double complex beta = add;
        p->imag(101, ta, tb, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
    }
}
static inline int block_left(const BlockTerm *o) { return o->tl && (o->m != 1 || o->k != 1); }
static inline int block_right(const BlockTerm *o) { return o->tr && (o->l != 1 || o->n != 1); }
static inline void block_xr(Pool *p, BlockTape *t, const BlockTerm *o, byte *out) {
    S u = t->program->unit;
    block_gemm(p, u, 111, o->tr, o->k, o->n, o->l, t->x + o->x * u, o->ldx, t->right + o->right * u,
               o->ldr, out, o->n, 1, 0);
}

static inline void block_product(Pool *p, BlockTape *t, const BlockTerm *o, const BlockTask *g,
                                 byte *lane, int add) {
    S u = t->program->unit, row = g->row;
    byte *c = t->y + (g->y + row * o->ldy) * u;
    double complex alpha = CMPLX(o->alpha[0], o->alpha[1]);
    int left = block_left(o), right = block_right(o);
    if (!left && o->tl)
        alpha *= block_scalar(t->left, o->left, u, o->tl);
    if (!right && o->tr)
        alpha *= block_scalar(t->right, o->right, u, o->tr);
    byte *x = t->x + u * o->x;
    if (left) {
        byte *a = t->left + (o->left + row * (block_normal(o->tl) ? o->ldl : 1)) * u;
        if (right) {
            if (o->temp == SIZE_MAX) {
                block_xr(p, t, o, lane);
                x = lane;
            } else
                x = t->work + u * o->temp;
        }
        block_gemm(p, u, o->tl, 111, g->rows, o->n, o->k, a, o->ldl, x, right ? o->n : o->ldx, c,
                   o->ldy, alpha, add);
        return;
    }
    x += row * o->ldx * u;
    if (right) {
        block_gemm(p, u, 111, o->tr, g->rows, o->n, o->l, x, o->ldx, t->right + o->right * u,
                   o->ldr, c, o->ldy, alpha, add);
        return;
    }
    for (S i = 0; i < (S)g->rows; i++) {
        if (u == 8) {
            const double *a = (double *)x + i * o->ldx;
            double *y = (double *)c + i * o->ldy;
            for (int j = 0; j < o->n; j++)
                y[j] = creal(alpha) * a[j] + (add ? y[j] : 0.);
        } else {
            const double complex *a = (double complex *)x + i * o->ldx;
            double complex *y = (double complex *)c + i * o->ldy;
            for (int j = 0; j < o->n; j++)
                y[j] = alpha * a[j] + (add ? y[j] : 0.);
        }
    }
}

static void block_run(Pool *p) {
    BlockTape *t = p->vector.x;
    const BlockProgram *q = t->program;
    if (q->count) {
        for (;;) {
            S chunk = q->count < 1024 ? 1 : 16;
            S j = atomic_fetch_add_explicit(&t->next, chunk, memory_order_relaxed);
            if (j >= q->count)
                break;
            S end = j + chunk < q->count ? j + chunk : q->count;
            for (; j < end; j++) {
                const BlockTerm *o = q->terms + q->first[j].begin;
                block_xr(p, t, o, t->work + q->unit * o->temp);
            }
        }
        synchronize(p);
    }
    byte *lane = NULL;
    if (q->stride) {
        S id = atomic_fetch_add_explicit(&t->lane, 1, memory_order_relaxed);
        lane = t->work + q->unit * (q->shared + id * q->stride);
    }
    for (;;) {
        S j = atomic_fetch_add_explicit(&t->group, 1, memory_order_relaxed);
        if (j >= q->outputs)
            break;
        const BlockTask *g = q->groups + j;
        for (S i = g->begin; i < g->end; i++)
            block_product(p, t, q->terms + i, g, lane, i != g->begin || p->vector.rows);
    }
}
static void block_submit(Pool *p, S kind, void *job, S lanes, S add) {
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    p->vector.kind = kind;
    p->vector.x = job;
    p->vector.rows = add;
    dispatch_locked(p, lanes);
    p->vector.x = NULL;
    p->vector.kind = CONTRACT;
    pthread_mutex_unlock(&p->lock);
    pthread_mutex_unlock(&p->submit);
}

int execute_block_tape(Pool *p, const BlockProgram *q, byte *x, byte *y, byte *left, byte *right,
                       byte *work, S add) {
    if (!p || !q || !x || !y || p->count != q->workers || ((q->shared || q->stride) && !work) ||
        add > 1)
        return -1;
    if (p->owner_pid != getpid())
        return -7;
    BlockTape tape = {.program = q, .x = x, .y = y, .left = left, .right = right, .work = work};
    atomic_init(&tape.next, 0);
    atomic_init(&tape.group, 0);
    atomic_init(&tape.lane, 0);
    S lanes = q->outputs > q->count ? q->outputs : q->count;
    block_submit(p, BLOCK_TAPE, &tape, lanes < p->count ? lanes : p->count, add);
    return 0;
}

// Resolve collisions by comparing all X @ R layout fields.
typedef struct {
    S y, end, start, count;
    int m, n, ldy, tile;
    double cost;
} BlockSpan;
static int block_offset_order(const void *a, const void *b) {
    S x = ((const BlockSpan *)a)->y, y = ((const BlockSpan *)b)->y;
    return (x > y) - (x < y);
}
static int block_cost_order(const void *a, const void *b) {
    double x = ((const BlockTask *)a)->cost, y = ((const BlockTask *)b)->cost;
    return (y > x) - (y < x);
}
static S block_slot(S key, S mask) {
    key ^= key >> 31;
    key *= UINT64_C(0x9e3779b97f4a7c15);
    return (key ^ (key >> 32)) & mask;
}
static int block_same(const BlockTerm *a, const BlockTerm *b) {
    return a->x == b->x && a->right == b->right && a->k == b->k && a->n == b->n && a->l == b->l &&
           a->ldx == b->ldx && a->ldr == b->ldr && a->tr == b->tr;
}
static int block_extent(int64_t start, int rows, int cols, int64_t ld, S *largest) {
    if (start < 0 || start >= (INT64_C(1) << 59) || ld < cols || ld > INT_MAX)
        return 0;
    S end = (S)start + (S)(rows - 1) * ld + cols;
    if (end >= ((S)1 << 59))
        return 0;
    if (*largest < end)
        *largest = end;
    return 1;
}
static int block_share(BlockProgram *q, S index) {
    BlockTerm *o = q->terms + index;
    S size = (S)o->k * o->n;
    if (size >= ((S)1 << 59) - q->shared)
        return 0;
    o->temp = q->shared;
    q->shared += size;
    q->first[q->count++] = (BlockTask){.begin = index, .cost = (double)size * o->l};
    return 1;
}

// List rows append four leading dimensions and encode identity factors as -1.
BlockProgram *record_block_table(S count, const int64_t *table, const double *alpha, S unit,
                                 S columns, S workers, S *sizes) {
    if (!count || count > INT_MAX || !table || !alpha || !sizes ||
        (columns != 10 && columns != 14) || (unit != 8 && unit != 16) || !workers || workers > 256)
        return NULL;
    S cap = 2, ng = 0;
    while (cap < 2 * count)
        cap *= 2;
    uint32_t *index = calloc(cap, sizeof(*index)), *ids = malloc(count * sizeof(*ids));
    BlockSpan *spans = malloc(count * sizeof(*spans));
    BlockProgram *q = calloc(1, sizeof(*q));
    if (!index || !ids || !spans || !q)
        goto fail;
    q->unit = unit;
    q->workers = workers;
    memset(sizes, 0, 7 * sizeof(*sizes));
    S mask = cap - 1;
    for (S i = 0; i < count; i++) {
        const int64_t *v = table + i * columns;
        for (int d = 0; d < 4; d++)
            if (v[d] < 1 || v[d] > INT_MAX)
                goto fail;
        if ((v[8] & ~3) || (v[9] & ~3))
            goto fail;
        int m = v[0], n = v[1];
        S y = v[5], slot = block_slot(y, mask);
        int64_t ldy = columns == 14 ? v[11] : n;
        while (index[slot] && spans[index[slot] - 1].y != y)
            slot = (slot + 1) & mask;
        if (!index[slot]) {
            S end = 0;
            if (!block_extent(v[5], m, n, ldy, &end))
                goto fail;
            index[slot] = ++ng;
            spans[ng - 1] =
                (BlockSpan){.y = y, .end = end, .start = ng - 1, .m = m, .n = n, .ldy = ldy};
        }
        S h = ids[i] = index[slot] - 1;
        BlockSpan *g = spans + h;
        if (g->m != m || g->n != n || g->ldy != ldy)
            goto fail;
        g->count++;
        g->cost += (double)n * ((m == 1 && v[2] == 1) ? v[3] : v[2]);
    }
    qsort(spans, ng, sizeof(*spans), block_offset_order);
    S cursor = 0;
    for (S h = 0; h < ng; h++) {
        BlockSpan *g = spans + h;
        if (g->y < sizes[1])
            goto fail;
        sizes[1] = g->end;
        index[g->start] = h;
        g->start = cursor;
        cursor += g->count;
        // Bound tile metadata for large descriptors.
        g->tile = g->m >= 64 && g->cost * g->m >= 262144 ? 32 : g->m;
        if (g->m > 32768 && g->tile == 32)
            g->tile = 1 + (g->m - 1) / 1024;
        q->outputs += 1 + (g->m - 1) / g->tile;
        g->cost = 0;
    }
    if (q->outputs > PTRDIFF_MAX / sizeof(BlockTask))
        goto fail;
    q->groups = malloc(q->outputs * sizeof(*q->groups));
    q->terms = malloc(count * sizeof(*q->terms));
    q->first = malloc(count * sizeof(*q->first));
    if (!q->groups || !q->terms || !q->first)
        goto fail;
    for (S i = 0; i < count; i++)
        ids[i] = index[ids[i]];
    memset(index, 0, cap * sizeof(*index));
    for (S i = 0; i < count; i++) {
        const int64_t *v = table + i * columns;
        BlockSpan *g = spans + ids[i];
        S at = g->start++;
        int m = v[0], n = v[1], k = v[2], l = v[3];
        byte tl = 111 + v[8], tr = 111 + v[9];
        if (unit == 8) {
            tl = block_normal(tl) ? 111 : 112;
            tr = block_normal(tr) ? 111 : 112;
        }
        int lc = block_normal(tl) ? k : m, rc = block_normal(tr) ? n : l;
        int64_t ldx = columns == 14 ? v[10] : l, ldl = columns == 14 ? v[12] : lc,
                ldr = columns == 14 ? v[13] : rc;
        if (!block_extent(v[4], k, l, ldx, sizes))
            goto fail;
        if (columns == 14 && v[6] == -1) {
            if (m != k)
                goto fail;
            tl = 0;
            ldl = 0;
        } else if (!block_extent(v[6], block_normal(tl) ? m : k, lc, ldl, sizes + 2))
            goto fail;
        if (columns == 14 && v[7] == -1) {
            if (n != l)
                goto fail;
            tr = 0;
            ldr = 0;
        } else if (!block_extent(v[7], block_normal(tr) ? l : n, rc, ldr, sizes + 3))
            goto fail;
        double re = alpha[i * (unit / 8)], im = unit == 16 ? alpha[2 * i + 1] : 0;
        if (!isfinite(re) || !isfinite(im))
            goto fail;
        BlockTerm *o = q->terms + at;
        *o = (BlockTerm){.x = v[4],
                         .left = v[6],
                         .right = v[7],
                         .temp = SIZE_MAX,
                         .m = m,
                         .n = n,
                         .k = k,
                         .l = l,
                         .ldx = ldx,
                         .ldy = g->ldy,
                         .ldl = ldl,
                         .ldr = ldr,
                         .tl = tl,
                         .tr = tr,
                         .alpha = {re, im}};
        if (!block_left(o) || !block_right(o))
            continue;
        S slot = block_slot(
            o->right ^ (o->x * 31) ^ ((S)k << 13) ^ ((S)n << 23) ^ ((S)l << 36) ^ tr, mask);
        while (index[slot] && !block_same(q->terms + index[slot] - 1, o))
            slot = (slot + 1) & mask;
        if (!index[slot]) {
            index[slot] = at + 1;
            if (g->tile < m && !block_share(q, at))
                goto fail;
        } else {
            S prev = index[slot] - 1;
            if (q->terms[prev].temp == SIZE_MAX && !block_share(q, prev))
                goto fail;
            o->temp = q->terms[prev].temp;
        }
    }
    S j = 0;
    for (S h = 0; h < ng; h++) {
        BlockSpan *g = spans + h;
        S begin = g->start - g->count;
        for (S i = begin; i < g->start; i++) {
            BlockTerm *o = q->terms + i;
            g->cost += (double)o->n * (block_left(o) ? o->k : block_right(o) ? o->l : 1);
            if (block_left(o) && block_right(o) && o->temp == SIZE_MAX) {
                S size = (S)o->k * o->n;
                if (q->stride < size)
                    q->stride = size;
                g->cost += (double)size * o->l / o->m;
            }
        }
        for (S row = 0; row < (S)g->m; row += g->tile) {
            int rows = g->m - row < (S)g->tile ? (int)(g->m - row) : g->tile;
            q->groups[j++] = (BlockTask){begin, g->start, g->y, row, rows, rows * g->cost};
        }
    }
    S active = workers < q->outputs ? workers : q->outputs;
    // The lane count includes workers needed only in stage one.
    if (q->count > active)
        active = q->count < workers ? q->count : workers;
    q->stride = (q->stride + 7) & ~(S)7;
    if (q->stride >= (((S)1 << 59) - q->shared) / active)
        goto fail;
    sizes[4] = q->shared + active * q->stride;
    sizes[5] = q->count;
    sizes[6] = q->outputs;
    qsort(q->first, q->count, sizeof(BlockTask), block_cost_order);
    qsort(q->groups, q->outputs, sizeof(BlockTask), block_cost_order);
    free(ids);
    free(index);
    free(spans);
    return q;
fail:
    free(ids);
    free(index);
    free(spans);
    free_block_program(q);
    return NULL;
}

// Row-major A appears as A^T to LAPACK, so thin SVD swaps the U and VT buffers.
enum factor_kind { BLOCK_GESDD, BLOCK_GESVD, BLOCK_SYEV, BLOCK_ZGESDD, BLOCK_ZHEEV };
typedef struct {
    S a, u, s, vt;
    int m, n;
} FactorOp;
typedef void (*BlockDD)(char *, int *, int *, double *, int *, double *, double *, int *, double *,
                        int *, double *, int *, int *, int *, S);
typedef void (*BlockVD)(char *, char *, int *, int *, double *, int *, double *, double *, int *,
                        double *, int *, double *, int *, int *, S, S);
typedef void (*BlockEV)(char *, char *, int *, double *, int *, double *, double *, int *, int *, S,
                        S);

typedef double complex BlockZ;
typedef void (*BlockZDD)(char *, int *, int *, BlockZ *, int *, double *, BlockZ *, int *, BlockZ *,
                         int *, BlockZ *, int *, double *, int *, int *, S);
typedef void (*BlockZEV)(char *, char *, int *, BlockZ *, int *, double *, BlockZ *, int *,
                         double *, int *, S, S);

static int factor_call(int kind, void *routine, int m, int n, void *a, void *u, double *s, void *vt,
                       void *work, int lwork, int *iwork, double *rwork) {
    int info = 0, d = m < n ? m : n;
    switch (kind) {
    case BLOCK_GESDD:
        ((BlockDD)routine)("S", &n, &m, a, &n, s, vt, &n, u, &d, work, &lwork, iwork, &info, 1);
        break;
    case BLOCK_GESVD:
        ((BlockVD)routine)("S", "S", &n, &m, a, &n, s, vt, &n, u, &d, work, &lwork, &info, 1, 1);
        break;
    case BLOCK_SYEV:
        ((BlockEV)routine)("V", "L", &n, a, &n, s, work, &lwork, &info, 1, 1);
        break;
    case BLOCK_ZGESDD:
        ((BlockZDD)routine)("S", &n, &m, a, &n, s, vt, &n, u, &d, work, &lwork, rwork, iwork, &info,
                            1);
        break;
    case BLOCK_ZHEEV:
        ((BlockZEV)routine)("V", "L", &n, a, &n, s, work, &lwork, rwork, &info, 1, 1);
        break;
    default:
        return -1;
    }
    return info;
}

int block_workspace(int kind, void *routine, int m, int n) {
    double dummy[2] = {0}, size[2] = {0};
    int iw;
    if (!routine || m < 1 || n < 1 ||
        factor_call(kind, routine, m, n, dummy, dummy, dummy, dummy, size, -1, &iw, dummy))
        return -1;
    return *size >= 1 && *size <= INT_MAX ? (int)*size : -1;
}

// Workspace cache collisions trigger a fresh LAPACK query.
typedef struct {
    int m, n, work;
} FactorSize;
static S factor_cost(const FactorOp *op) {
    return (S)op->m * op->n * (op->m < op->n ? op->m : op->n);
}
static int factor_order(const void *a, const void *b) {
    const FactorOp *x = a, *y = b;
    S u = factor_cost(x), v = factor_cost(y);
    if (u != v)
        return u < v ? 1 : -1;
    return (x->a > y->a) - (x->a < y->a);
}

// The pool lock protects compilation of the immutable schedule.
int record_factors(int kind, void *routine, S count, const int64_t *dims, FactorOp *ops,
                   FactorSize *memo, S *sizes) {
    S a = 0, u = 0, s = 0, vt = 0, matrix = 0, lw = 0, iw = 1, rw = 1;
    int eigen = kind == BLOCK_SYEV || kind == BLOCK_ZHEEV;
    for (S j = 0; j < count; j++) {
        int64_t m = dims[2 * j], n = dims[2 * j + 1];
        if (m < 1 || n < 1 || m > INT_MAX || n > INT_MAX || (eigen && m != n))
            return -1;
        S r = m < n ? m : n, hi = m < n ? n : m, size = m * n;
        if (r >= 16384 || 8 * r > INT_MAX || a + size >= (UINT64_C(1) << 59))
            return -2;
        FactorSize *slot = memo + ((m * 131 + n) % 1024);
        if (slot->m != m || slot->n != n) {
            int w = block_workspace(kind, routine, (int)m, (int)n);
            if (w < 1)
                return -3;
            *slot = (FactorSize){(int)m, (int)n, w};
        }
        if ((S)slot->work > lw)
            lw = slot->work;
        if (size > matrix)
            matrix = size;
        if ((kind == BLOCK_GESDD || kind == BLOCK_ZGESDD) && iw < 8 * r)
            iw = 8 * r;
        if (kind == BLOCK_ZGESDD) {
            S p = 5 * r + 7, q = 2 * hi + 2 * r + 1, need = r * (p > q ? p : q);
            if (need > (UINT64_C(1) << 59))
                return -2;
            if (need > rw)
                rw = need;
        }
        if (kind == BLOCK_ZHEEV && rw < 3 * r - 2)
            rw = 3 * r - 2;
        ops[j] = (FactorOp){a, u, s, vt, (int)m, (int)n};
        a += size;
        u += m * r;
        s += r;
        if (!eigen)
            vt += n * r;
    }
    qsort(ops, count, sizeof(*ops), factor_order);
    S values[] = {a, u, s, vt, matrix, lw, iw, rw};
    memcpy(sizes, values, sizeof(values));
    return 0;
}

typedef struct {
    int kind, lwork;
    void *routine;
    const FactorOp *ops;
    S count, matrix, integers, reals;
    byte *a, *u, *vt, *scratch;
    double *s, *rwork;
    int *iwork, *status;
    atomic_size_t next;
} BlockLapack;

static void factor_lane(BlockLapack *b, S id) {
    S unit = b->kind >= BLOCK_ZGESDD ? 16 : 8;
    byte *a = b->scratch + unit * id * (b->matrix + b->lwork);
    for (;;) {
        S j = atomic_fetch_add_explicit(&b->next, 1, memory_order_relaxed);
        if (j >= b->count)
            return;
        FactorOp op = b->ops[j];
        S size = (S)op.m * op.n;
        const double *src = (const double *)(b->a + unit * op.a);
        double *dst = (double *)a;
        if (b->kind == BLOCK_SYEV || b->kind == BLOCK_ZHEEV) {
            // Read row-major upper as column-major lower and ignore imaginary diagonal parts.
            S n = op.n, width = unit / sizeof(double);
            memset(a, 0, size * unit);
            for (S row = 0; row < n; ++row) {
                S diag = (row * n + row) * width;
                dst[diag] = src[diag];
                S len = (n - row - 1) * unit;
                if (len)
                    memcpy(dst + diag + width, src + diag + width, len);
            }
            src = dst;
        }
        for (S i = 0; i < size * (unit / 8); ++i) {
            double v = src[i];
            if (!isfinite(v)) {
                b->status[j] = INT_MIN;
                break;
            }
            dst[i] = v;
        }
        if (b->status[j])
            continue;
        b->status[j] = factor_call(b->kind, b->routine, op.m, op.n, a, b->u + unit * op.u,
                                   b->s + op.s, b->vt + unit * op.vt, a + unit * b->matrix,
                                   b->lwork, b->iwork + id * b->integers, b->rwork + id * b->reals);
        if (b->kind == BLOCK_SYEV && !b->status[j]) {
            for (S i = 0; i < (S)op.n; i++)
                for (S k = 0; k < (S)op.n; k++)
                    ((double *)b->u)[op.u + i * op.n + k] = ((double *)a)[k * op.n + i];
        } else if (b->kind == BLOCK_ZHEEV && !b->status[j]) {
            // Conjugate eigenvectors of A^T to recover those of Hermitian A.
            for (S i = 0; i < (S)op.n; i++)
                for (S k = 0; k < (S)op.n; k++)
                    ((BlockZ *)b->u)[op.u + i * op.n + k] = conj(((BlockZ *)a)[k * op.n + i]);
        }
    }
}

static void block_factor(Pool *p, S id) { factor_lane(p->vector.x, id); }

int execute_block_lapack(Pool *p, int kind, void *routine, const FactorOp *ops, S count, S matrix,
                         int lwork, S integers, S reals, byte *a, byte *u, double *s, byte *vt,
                         byte *scratch, int *iwork, double *rwork, int *status) {
    if (!p || !routine || !ops || !count || !matrix || lwork < 1 || !a || !u || !s || !vt ||
        !scratch || !iwork || !rwork || !status)
        return -1;
    if (p->owner_pid != getpid())
        return -7;
    memset(status, 0, count * sizeof(*status));
    BlockLapack job = {.kind = kind,
                       .lwork = lwork,
                       .routine = routine,
                       .ops = ops,
                       .count = count,
                       .matrix = matrix,
                       .integers = integers,
                       .reals = reals,
                       .rwork = rwork,
                       .a = a,
                       .u = u,
                       .s = s,
                       .vt = vt,
                       .scratch = scratch,
                       .iwork = iwork,
                       .status = status};
    atomic_init(&job.next, 0);
    S cost = 0;
    for (S i = 0; i < count && cost < 2048; i++)
        cost += factor_cost(ops + i);
    if (cost < 2048) {
        factor_lane(&job, 0);
    } else {
        block_submit(p, BLOCK_LAPACK, &job, count < p->count ? count : p->count, 0);
    }
    return 0;
}
