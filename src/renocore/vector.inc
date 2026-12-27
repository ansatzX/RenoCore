static void KERNEL(Pool *pool, S lane) {
    Vector *job = &pool->vector;
    S n = job->size, lanes = pool->active, lo = n * lane / lanes, hi = n * (lane + 1) / lanes;
    S k = job->rows, roots = job->roots;
    T *x = job->x, *y = job->y, *z = job->z, *w = job->w, *v = job->v;
    T *partial = job->partial;
    double s = job->scalar, acc = 0;
    switch (job->kind) {
    case INSTALL_PROJECT:
    case INSTALL:
        if (z != x)
            memcpy(z + lo, x + lo, (hi - lo) * sizeof(T));
        if (job->kind == INSTALL) {
            if (w != y)
                memcpy(w + lo, y + lo, (hi - lo) * sizeof(T));
            break;
        }
        // Each lane reads only its own stripe of the new row.
        if (w + (k - 1) * n != y)
            memcpy(w + (k - 1) * n + lo, y + lo, (hi - lo) * sizeof(T));
        y = w;
        /* fall through */
    case PROJECT:
        for (S i = 0; i < k; i++) {
            T sum = 0;
            for (S j = lo; j < hi; j++)
                sum += CONJ(x[j]) * y[i * n + j];
            partial[lane * k + i] = sum;
        }
        break;
    case PAIR_RESIDUAL:
    case PAIR:
        for (S r = 0; r < roots; r++) {
            T *res = job->res;
            acc = 0;
            S j = lo;
            for (; j + 8 <= hi; j += 8) {
                T A[8], B[8];
                for (S h = 0; h < 8; h++) {
                    A[h] = v[(k - 1) * roots + r] * x[(k - 1) * n + j + h];
                    B[h] = v[(k - 1) * roots + r] * y[(k - 1) * n + j + h];
                }
                for (S i = k - 1; i-- > 0;) {
                    T coeff = v[i * roots + r];
                    for (S h = 0; h < 8; h++) {
                        A[h] += coeff * x[i * n + j + h];
                        B[h] += coeff * y[i * n + j + h];
                    }
                }
                memcpy(z + r * n + j, A, sizeof(A));
                memcpy(w + r * n + j, B, sizeof(B));
                if (job->kind == PAIR_RESIDUAL) {
                    for (S h = 0; h < 8; h++) {
                        T a = B[h] - job->energies[r] * A[h];
                        res[r * n + j + h] = a;
                        acc += REAL(CONJ(a) * a);
                    }
                }
            }
            for (; j < hi; j++) {
                T a = 0, b = 0;
                for (S i = k; i-- > 0;) {
                    a += v[i * roots + r] * x[i * n + j];
                    b += v[i * roots + r] * y[i * n + j];
                }
                z[r * n + j] = a;
                w[r * n + j] = b;
                if (job->kind == PAIR_RESIDUAL) {
                    T d = b - job->energies[r] * a;
                    res[r * n + j] = d;
                    acc += REAL(CONJ(d) * d);
                }
            }
            if (job->kind == PAIR_RESIDUAL)
                partial[r * lanes + lane] = acc;
        }
        break;
    case CONDITION:
    case TRIAL: {
        // Separate scratch rows protect late readers across MGS reductions.
        for (S j = lo; j < hi; j++) {
            T denom = y[j] - s + 1e-4;
            if (denom == 0 || !isfinite(creal(denom)) || !isfinite(cimag(denom))) {
                // All lanes must reach the reduction even on failure.
                acc = NAN;
                break;
            }
            T a = x[j] = x[j] / denom;
            acc += REAL(CONJ(a) * a);
        }
        partial[lane] = acc;
        synchronize(pool);
        acc = REAL(partial[0]);
        for (S t = 1; t < lanes; t++)
            acc += REAL(partial[t]);
        // Discard the in-place result if any lane fails.
        if (!isfinite(acc) || acc <= 0) {
            if (!lane)
                job->norm = NAN;
            break;
        }
        double norm = sqrt(acc);
        double scale = 1. / norm;
        for (S j = lo; j < hi; j++)
            x[j] *= scale;
        if (job->kind == CONDITION) {
            if (!lane)
                job->norm = norm;
            break;
        }
        partial += lanes;
        y = z;
    }
        /* fall through */
    case MGS:
        for (S i = 0; i < k; i++) {
            T sum = 0;
            for (S j = lo; j < hi; j++)
                sum += CONJ(y[i * n + j]) * x[j];
            partial[i * lanes + lane] = sum;
            synchronize(pool);
            sum = partial[i * lanes];
            for (S t = 1; t < lanes; t++)
                sum += partial[i * lanes + t];
            for (S j = lo; j < hi; j++)
                x[j] -= y[i * n + j] * sum;
        }
        if (job->kind == MGS)
            break;
        partial += k * lanes;
        acc = 0;
        s = job->lindep;
        goto norm_and_scale;
    case SCALE:
        for (S j = lo; j < hi; j++)
            z[j] = x[j] * SCALE_FACTOR(s, job->lindep);
        break;
    default:
    norm_and_scale:
        for (S j = lo; j < hi; j++) {
            T a = x[j];
            if (job->kind == RESIDUAL)
                z[j] = a = y[j] - s * a;
            acc += REAL(CONJ(a) * a);
        }
        partial[lane] = acc;
        synchronize(pool);
        acc = REAL(partial[0]);
        for (S t = 1; t < lanes; t++)
            acc += REAL(partial[t]);
        double norm = sqrt(acc);
        if (!lane)
            job->norm = norm;
        // A zero projection residual indicates linear dependence.
        if ((job->kind == NORMALIZE || job->kind == TRIAL) && isfinite(norm) && norm > 0 &&
            norm * norm > s) {
            double inv = 1. / norm;
            for (S j = lo; j < hi; j++)
                x[j] *= inv;
        }
    }
}
#undef KERNEL
#undef CONJ
#undef REAL
#undef T
#undef SCALE_FACTOR
