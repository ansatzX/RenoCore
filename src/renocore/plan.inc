#include <float.h>
typedef double complex Z;
typedef void (*Stev)(char *, int *, double *, double *, double *, int *, double *, int *);

// NULL src denotes the operator input. Nonzero rank requires packing in destination order.
typedef struct {
    byte *src, *tmp;
    S rank;
    S *shape, *strides;
} Operand;
typedef struct {
    Operand a, b;
    byte *out;
    S m, n, k;
} Product;
typedef struct program {
    Job *chain;
    Product *steps;
    S count, unit;
    byte *input, *output;
    Operand in_pack, result;
    S size, limit;
    Z *basis;
    Stev stev;
    double dt_real, dt_imag, tol;
    int status;
    // Shared across lanes of one invocation.
    double alpha[KMAX], beta[KMAX], partial[256][8];
    Z coeff[KMAX];
    long double log_scale;
} Program;

static inline S partition(S n, S lane, S lanes) {
    return (n / lanes) * lane + (n % lanes) * lane / lanes;
}

// Lanes pack disjoint rows, including partial outer rows.
static void reorder(Operand a, byte *src, byte *dst, S unit, S size, S id, S lanes) {
    S i = partition(size, id, lanes), end = partition(size, id + 1, lanes);
    if (i == end)
        return;
    if (!a.rank) {
        memcpy(dst + i * unit, src + i * unit, (end - i) * unit);
        return;
    }
    S inner = a.shape[a.rank - 1], stride = a.strides[a.rank - 1];
    while (i < end) {
        S offset = 0, row = i / inner, len = inner - i % inner;
        for (S j = a.rank - 1; j > 0; --j) {
            offset += (row % a.shape[j - 1]) * a.strides[j - 1];
            row /= a.shape[j - 1];
        }
        offset += (i % inner) * stride;
        if (len > end - i)
            len = end - i;
        if (stride == 1) {
            memcpy(dst + i * unit, src + offset * unit, len * unit);
        } else if (unit == 8) {
            for (S j = 0; j < len; j++)
                ((double *)dst)[i + j] = ((double *)src)[offset + j * stride];
        } else {
            for (S j = 0; j < len; j++)
                ((Z *)dst)[i + j] = ((Z *)src)[offset + j * stride];
        }
        i += len;
    }
}
static byte *pack_operand(Pool *p, S id, Operand a, byte *x, S size) {
    byte *src = a.src ? a.src : x;
    if (!a.rank)
        return src;
    reorder(a, src, a.tmp, p->program->unit, size, id, p->active);
    return a.tmp;
}
static void apply_matvec(Pool *p, S id, byte *x, byte *out) {
    Program *r = p->program;
    if (r->chain) {
        Job j = *r->chain;
        j.y = x;
        j.out = out;
        run_job(p, id, j);
        return;
    }
    for (S j = 0; j < r->count; j++) {
        Product a = r->steps[j];
        byte *left = pack_operand(p, id, a.a, x, a.m * a.k);
        byte *right = pack_operand(p, id, a.b, x, a.k * a.n);
        if (a.a.rank || a.b.rank)
            synchronize(p);
        // Fixed GEMM tiles prevent lane-dependent rounding from perturbing degenerate subspaces.
        byte *z = a.out ? a.out : out;
        const S tile = a.m <= 384 ? 16 : 32;
        const S width = a.m <= 384 && a.n > 512 ? 512 : a.n;
        const S cols = (a.n - 1) / width + 1;
        const S blocks = ((a.m - 1) / tile + 1) * cols;
        for (S block = id; block < blocks; block += p->active) {
            S lo = block / cols * tile, col = block % cols * width;
            S rows = a.m - lo < tile ? a.m - lo : tile;
            S n = a.n - col < width ? a.n - col : width;
            mul_stride(p, r->unit, rows, n, a.k, left + lo * a.k * r->unit,
                       right + col * r->unit, z + (lo * a.n + col) * r->unit, a.n);
        }
        if (a.out)
            synchronize(p);
    }
    if (r->result.rank)
        reorder(r->result, r->result.src, out, r->unit, r->size, id, p->active);
}
static inline double norm_sq(Z x) {
    return creal(x) * creal(x) + cimag(x) * cimag(x);
}
static double reduction(Pool *p, S id, double value) {
    Program *r = p->program;
    r->partial[id][0] = value;
    synchronize(p);
    double sum = 0;
    for (S t = 0; t < p->active; t++)
        sum += r->partial[t][0];
    synchronize(p);
    return sum;
}
// Zero-pad prior coefficients to compare iterates without reconstructing vectors.
static int convergence(Program *r, int m) {
    Z dt = r->dt_real + I * r->dt_imag;
    double beta = r->beta[m - 1];
    if (!isfinite(beta) || !isfinite(r->alpha[m - 1]))
        return -2;
    // The final beta measures residual size and lies outside the tridiagonal.
    double hnorm = 0;
    for (int i = 0; i < m; ++i) {
        double row = fabs(r->alpha[i]) + (i ? r->beta[i - 1] : 0);
        hnorm = fmax(hnorm, row + (i + 1 < m ? r->beta[i] : 0));
    }
    int breakdown = (S)m >= r->size || beta <= 16 * DBL_EPSILON * hnorm ||
                    beta * cabs(dt) <= fmin(1e-15, r->tol);
    if (!breakdown && m % 2 && (S)m < r->limit)
        return 0;
    double d[KMAX], e[KMAX], q[KMAX * KMAX], work[2 * KMAX];
    memcpy(d, r->alpha, m * sizeof(double));
    if (m > 1)
        memcpy(e, r->beta, (m - 1) * sizeof(double));
    // Center the spectrum to avoid subtracting large exponents.
    long double sum = 0;
    for (int i = 0; i < m; ++i)
        sum += d[i];
    double center = (double)(sum / m);
    for (int i = 0; i < m; ++i)
        d[i] -= center;
    int info;
    r->stev("V", &m, d, e, q, &m, work, &info);
    if (info)
        return -3;
    // Shift the largest real exponent to zero and restore its scale once.
    double edge = d[r->dt_real < 0 ? 0 : m - 1];
    long double mu = ((long double)center + edge) * r->dt_real;
    Z c[KMAX] = {0};
    for (int j = 0; j < m; ++j) {
        double phase = r->dt_imag * (center + d[j]);
        Z f = q[j * m] * cexp(r->dt_real * (d[j] - edge) + I * phase);
        for (int i = 0; i < m; ++i)
            c[i] += f * q[j * m + i];
    }
    long double common = fmaxl(mu, r->log_scale);
    double now = (double)expl(mu - common);
    double old = (double)expl(r->log_scale - common);
    double diff = 0, norm = 0;
    for (int i = 0; i < m; ++i) {
        diff = hypot(diff, cabs(now * c[i] - old * r->coeff[i]));
        norm = hypot(norm, cabs(c[i]));
        r->coeff[i] = c[i];
    }
    r->log_scale = mu;
    if (!isfinite(diff) || !isfinite(norm) || !isfinite(mu))
        return -2;
    if (breakdown || (m >= 3 && now > 0 && norm > 0 && diff <= r->tol * now * norm))
        return m;
    return (S)m == r->limit ? -4 : 0;
}
static void finish_program(Pool *p, S id) {
    Program *r = p->program;
    if (r->chain && r->result.rank) {
        synchronize(p);
        reorder(r->result, r->result.src, r->output, r->unit, r->size, id, p->active);
    }
}

static void apply_program(Pool *p, S id, byte *input, byte *output) {
    apply_matvec(p, id, input, output);
    finish_program(p, id);
}

static void run_program_complex(Pool *p, S id, byte *input, byte *output) {
    Program *r = p->program;
    S n = r->size, lo = partition(n, id, p->active), hi = partition(n, id + 1, p->active);
    Z *x = (Z *)input, *out = (Z *)output;
    // Scale components before squaring to avoid overflow even in the complex modulus.
    double peak = 0;
    for (S i = lo; i < hi; ++i) {
        if (!isfinite(creal(x[i])) || !isfinite(cimag(x[i]))) {
            peak = INFINITY;
            break;
        }
        peak = fmax(peak, fmax(fabs(creal(x[i])), fabs(cimag(x[i]))));
    }
    r->partial[id][0] = peak;
    synchronize(p);
    for (S t = 0; t < p->active; ++t)
        peak = fmax(peak, r->partial[t][0]);
    synchronize(p);
    if (peak == 0 || !isfinite(peak)) {
        if (!id)
            r->status = peak == 0 ? 1 : -2;
        for (S i = lo; i < hi; i++)
            ((Z *)r->output)[i] = 0;
        return;
    }
    double s = 0;
    for (S i = lo; i < hi; ++i) {
        r->basis[i] = x[i] / peak;
        s += norm_sq(r->basis[i]);
    }
    double norm = sqrt(reduction(p, id, s));
    for (S i = lo; i < hi; ++i)
        r->basis[i] /= norm;
    for (S j = 0; j < r->limit && j < n; j++) {
        Z *v = r->basis + j * n, *w = v + n;
        synchronize(p);
        apply_matvec(p, id, (byte *)v, (byte *)w);
        synchronize(p);
        double a;
        if (n <= KMAX) {
            // CGS2 reads partial dots in lane order before the next pass reuses them.
            a = 0;
            for (int pass = 0; pass < 2; ++pass) {
                for (S k = 0; k <= j; ++k) {
                    const Z *u = r->basis + k * n;
                    Z dot = 0;
                    for (S i = lo; i < hi; ++i)
                        dot += CMPLX(creal(u[i]) * creal(w[i]) + cimag(u[i]) * cimag(w[i]),
                                     creal(u[i]) * cimag(w[i]) - cimag(u[i]) * creal(w[i]));
                    p->lanes[id].dots[k] = dot;
                }
                synchronize(p);
                Z h[KMAX] = {0};
                for (S lane = 0; lane < p->active; ++lane)
                    for (S k = 0; k <= j; ++k)
                        h[k] += p->lanes[lane].dots[k];
                a += creal(h[j]);
                // Vectorize across coordinates to preserve basis order.
                for (S start = lo; start < hi; start += 256) {
                    S len = hi - start < 256 ? hi - start : 256;
                    Z projection[256];
                    memset(projection, 0, len * sizeof(*projection));
                    for (S k = 0; k <= j; ++k) {
                        const Z *u = r->basis + k * n + start;
                        double re = creal(h[k]), im = cimag(h[k]);
                        for (S i = 0; i < len; ++i) {
                            double x = creal(u[i]), y = cimag(u[i]);
                            projection[i] += CMPLX(re * x - im * y, re * y + im * x);
                        }
                    }
                    for (S i = 0; i < len; ++i)
                        w[start + i] -= projection[i];
                }
                if (!pass)
                    synchronize(p);
            }
            s = 0;
            for (S i = lo; i < hi; ++i)
                s += norm_sq(w[i]);
        } else {
            const Z *prev = j ? v - n : v;
            s = 0;
            for (S i = lo; i < hi; i++)
                s += creal(v[i]) * creal(w[i]) + cimag(v[i]) * cimag(w[i]);
            a = reduction(p, id, s);
            double b = j ? r->beta[j - 1] : 0;
            s = 0;
            for (S i = lo; i < hi; i++) {
                w[i] -= a * v[i] + b * prev[i];
                s += norm_sq(w[i]);
            }
        }
        double beta = sqrt(reduction(p, id, s));
        if (!id) {
            r->alpha[j] = a;
            r->beta[j] = beta;
            r->status = convergence(r, j + 1);
        }
        synchronize(p);
        if (r->status < 0)
            return;
        if (r->status > 0)
            break;
        for (S i = lo; i < hi; i++)
            w[i] /= beta;
    }
    // Combine norm and spectral scale before narrowing to avoid intermediate overflow.
    long double amplitude = (long double)peak * norm * expl(r->log_scale);
    if (amplitude > DBL_MAX) {
        synchronize(p);
        if (!id)
            r->status = -5;
        return;
    }
    double scale = (double)amplitude;
    for (S t = lo; t < hi; t += 512) {
        S end = hi - t < 512 ? hi : t + 512;
        for (S i = t; i < end; i++)
            out[i] = 0;
        for (int j = 0; j < r->status; j++) {
            Z f = scale * r->coeff[j];
            Z *v = r->basis + n * j;
            for (S i = t; i < end; i++)
                out[i] += f * v[i];
        }
    }
    finish_program(p, id);
}

static void run_program_real(Pool *p, S id, byte *input, byte *output) {
    Program *r = p->program;
    S n = r->size, lo = partition(n, id, p->active), hi = partition(n, id + 1, p->active);
    double *x = (double *)input, *out = (double *)output;
    double *basis = (double *)r->basis;
    double peak = 0;
    for (S i = lo; i < hi; ++i) {
        if (!isfinite(x[i])) {
            peak = INFINITY;
            break;
        }
        peak = fmax(peak, fabs(x[i]));
    }
    r->partial[id][0] = peak;
    synchronize(p);
    for (S t = 0; t < p->active; ++t)
        peak = fmax(peak, r->partial[t][0]);
    synchronize(p);
    if (peak == 0 || !isfinite(peak)) {
        if (!id)
            r->status = peak == 0 ? 1 : -2;
        for (S i = lo; i < hi; i++)
            ((double *)r->output)[i] = 0;
        return;
    }
    double s = 0;
    for (S i = lo; i < hi; ++i) {
        basis[i] = x[i] / peak;
        s += basis[i] * basis[i];
    }
    double norm = sqrt(reduction(p, id, s));
    for (S i = lo; i < hi; ++i)
        basis[i] /= norm;
    for (S j = 0; j < r->limit && j < n; j++) {
        double *v = basis + j * n, *w = v + n;
        synchronize(p);
        apply_matvec(p, id, (byte *)v, (byte *)w);
        synchronize(p);
        double a;
        if (n <= KMAX) {
            a = 0;
            for (int pass = 0; pass < 2; ++pass) {
                for (S k = 0; k <= j; ++k) {
                    const double *u = basis + k * n;
                    double dot = 0;
                    for (S i = lo; i < hi; ++i)
                        dot += u[i] * w[i];
                    p->lanes[id].real_dots[k] = dot;
                }
                synchronize(p);
                double h[KMAX] = {0};
                for (S lane = 0; lane < p->active; ++lane)
                    for (S k = 0; k <= j; ++k)
                        h[k] += p->lanes[lane].real_dots[k];
                a += h[j];
                for (S start = lo; start < hi; start += 256) {
                    S len = hi - start < 256 ? hi - start : 256;
                    double projection[256];
                    memset(projection, 0, len * sizeof(*projection));
                    for (S k = 0; k <= j; ++k) {
                        const double *u = basis + k * n + start;
                        for (S i = 0; i < len; ++i)
                            projection[i] += h[k] * u[i];
                    }
                    for (S i = 0; i < len; ++i)
                        w[start + i] -= projection[i];
                }
                if (!pass)
                    synchronize(p);
            }
            s = 0;
            for (S i = lo; i < hi; ++i)
                s += w[i] * w[i];
        } else {
            const double *prev = j ? v - n : v;
            s = 0;
            for (S i = lo; i < hi; i++)
                s += v[i] * w[i];
            a = reduction(p, id, s);
            double b = j ? r->beta[j - 1] : 0;
            s = 0;
            for (S i = lo; i < hi; i++) {
                w[i] -= a * v[i] + b * prev[i];
                s += w[i] * w[i];
            }
        }
        double beta = sqrt(reduction(p, id, s));
        if (!id) {
            r->alpha[j] = a;
            r->beta[j] = beta;
            r->status = convergence(r, j + 1);
        }
        synchronize(p);
        if (r->status < 0)
            return;
        if (r->status > 0)
            break;
        for (S i = lo; i < hi; i++)
            w[i] /= beta;
    }
    long double amplitude = (long double)peak * norm * expl(r->log_scale);
    if (amplitude > DBL_MAX) {
        synchronize(p);
        if (!id)
            r->status = -5;
        return;
    }
    double scale = (double)amplitude;
    for (S t = lo; t < hi; t += 512) {
        S end = hi - t < 512 ? hi : t + 512;
        for (S i = t; i < end; i++)
            out[i] = 0;
        for (int j = 0; j < r->status; j++) {
            double f = scale * creal(r->coeff[j]);
            double *v = basis + n * j;
            for (S i = t; i < end; i++)
                out[i] += f * v[i];
        }
    }
    finish_program(p, id);
}

static void run_program(Pool *p, S id) {
    Program *r = p->program;
    byte *input = r->input, *output = r->output;
    // Spectator-first coordinates persist across the entire Krylov basis.
    if (r->in_pack.rank) {
        Job *j = r->chain;
        input = pack_operand(p, id, r->in_pack, input, j->batch * j->b * j->c * j->d);
        output = r->result.src;
        synchronize(p);
    }
    if (!r->limit)
        apply_program(p, id, input, output);
    else if (r->unit == 8)
        run_program_real(p, id, input, output);
    else
        run_program_complex(p, id, input, output);
}
