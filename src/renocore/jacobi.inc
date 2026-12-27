// Jacobi normalization uses a lane-independent reduction order.
static void KERNEL(Pool *pool, S lane) {
    Vector *job = &pool->vector;
    S n = job->size, lanes = pool->active, k = job->rows;
    T *x = job->x, *y = job->y, *z = job->z, *partial = job->partial;
    double s = job->scalar, acc = 0;
    S stripes = n < 64 ? n : 64;
    double cutoff = *job->energies;
    for (S t = lane; t < stripes; t += lanes) {
        double sum = 0;
        for (S j = n * t / stripes; j < n * (t + 1) / stripes; j++) {
            T d = s - y[j];
            double mag = hypot(creal(d), cimag(d));
            if (!isfinite(mag)) {
                sum = NAN;
                break;
            }
            T a = x[j];
            if (mag > cutoff)
                a = x[j] = a / d;
            sum += REAL(CONJ(a) * a);
        }
        partial[t] = sum;
    }
    synchronize(pool);
    for (S t = 0; t < stripes; t++)
        acc += REAL(partial[t]);
    if (!isfinite(acc) || acc <= 0) {
        if (!lane)
            job->norm = NAN;
        return;
    }
    double norm = sqrt(acc);
    for (S t = lane; t < stripes; t += lanes)
        for (S j = n * t / stripes; j < n * (t + 1) / stripes; j++)
            x[j] /= norm;
    if (job->kind == TRIAL) {
        for (S i = 0; i < k; i++) {
            partial += stripes;
            for (S t = lane; t < stripes; t += lanes) {
                T dot = 0;
                for (S j = n * t / stripes; j < n * (t + 1) / stripes; j++)
                    dot += CONJ(z[i * n + j]) * x[j];
                partial[t] = dot;
            }
            synchronize(pool);
            T dot = 0;
            for (S t = 0; t < stripes; t++)
                dot += partial[t];
            for (S t = lane; t < stripes; t += lanes)
                for (S j = n * t / stripes; j < n * (t + 1) / stripes; j++)
                    x[j] -= z[i * n + j] * dot;
        }
        partial += stripes;
        for (S t = lane; t < stripes; t += lanes) {
            double sum = 0;
            for (S j = n * t / stripes; j < n * (t + 1) / stripes; j++)
                sum += REAL(CONJ(x[j]) * x[j]);
            partial[t] = sum;
        }
        synchronize(pool);
        acc = 0;
        for (S t = 0; t < stripes; t++)
            acc += REAL(partial[t]);
        norm = sqrt(acc);
        if (isfinite(norm) && norm > 0 && norm * norm > job->lindep)
            for (S t = lane; t < stripes; t += lanes)
                for (S j = n * t / stripes; j < n * (t + 1) / stripes; j++)
                    x[j] /= norm;
    }
    if (!lane)
        job->norm = norm;
    return;
}
#undef KERNEL
#undef REAL
#undef CONJ
#undef T
