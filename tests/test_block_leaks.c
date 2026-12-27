// Standalone lifetime checks for the private ABI.
#include "../src/renocore/pool.c"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>

static void *symbol(void *lib, const char *name) {
    char scoped[80];
    snprintf(scoped, sizeof(scoped), "scipy_%s", name);
    void *fn = dlsym(lib, scoped);
    if (!fn)
        fn = dlsym(lib, name);
    assert(fn);
    return fn;
}

static void factors(Pool *pool, void *lib) {
    FactorOp ops[] = {{0, 0, 0, 0, 2, 2}, {4, 4, 2, 4, 2, 2}};
    const char *names[] = {"dgesdd_", "dgesvd_", "dsyev_", "zgesdd_", "zheev_"};
    for (int k = BLOCK_GESDD; k <= BLOCK_ZHEEV; k++) {
        void *fn = symbol(lib, names[k]);
        int lw = block_workspace(k, fn, 2, 2);
        assert(lw > 0);
        S unit = k >= BLOCK_ZGESDD ? 16 : 8;
        byte *work = calloc(2 * (4 + lw), unit);
        byte *a = calloc(8, unit), *u = calloc(8, unit), *v = calloc(8, unit);
        assert(work && a && u && v);
        double s[4], rw[68];
        int iw[32], status[2];
        for (int i = 0; i < 8; i++)
            ((double *)(a + i * unit))[0] = (i % 4 == 0) ? 2 : (i % 4 == 3);
        if (k == BLOCK_SYEV || k == BLOCK_ZHEEV)
            ((double *)(a + 2 * unit))[0] = NAN; // Unused lower triangle.
        if (k == BLOCK_ZHEEV)
            ((double *)a)[1] = NAN; // Unused imaginary diagonal.
        assert(!execute_block_lapack(pool, k, fn, ops, 2, 4, lw, 16, 34, a, u, s, v, work, iw, rw,
                                     status));
        assert(!status[0] && !status[1]);
        assert(fabs(s[0] + s[1] - 3) < 1e-12 && fabs(s[2] + s[3] - 3) < 1e-12);
        ((double *)(a + unit))[0] = NAN;
        assert(!execute_block_lapack(pool, k, fn, ops, 2, 4, lw, 16, 34, a, u, s, v, work, iw, rw,
                                     status));
        assert(status[0] == INT_MIN && !status[1]);
        free(work);
        free(a);
        free(u);
        free(v);
    }
}

int main(int argc, char **argv) {
    assert(argc == 2);
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(lib);
    for (int pass = 0; pass < 4; pass++) {
        Pool *pool =
            create_pool(2, (DG)symbol(lib, "cblas_dgemm"), (ZG)symbol(lib, "cblas_zgemm"), NULL, 0);
        assert(pool);
        int64_t desc[] = {2, 2, 2, 2, 0, 0, 0, 0, 3, 2, 2, 2, 2, 2, 0, 4, 0, 0, 0, 1};
        double complex x[] = {1, 0, 0, 1}, coeff[] = {1, 2}, y[8];
        S sizes[7];
        for (int shared = 0; shared < 2; shared++) {
            desc[19] = shared ? 2 : 1;
            BlockProgram *q = record_block_table(2, desc, (double *)coeff, 16, 10, 2, sizes);
            assert(q && sizes[5] == (S)shared && sizes[6] == 2);
            byte *work = calloc(sizes[4], 16);
            assert(work);
            assert(!execute_block_tape(pool, q, (byte *)x, (byte *)y, (byte *)x, (byte *)x, work, 0));
            assert(y[0] == 1 && y[3] == 1 && y[4] == 2 && y[7] == 2);
            free(work);
            free_block_program(q);
        }
        desc[17] = -1;
        assert(!record_block_table(2, desc, (double *)coeff, 16, 10, 2, sizes));
        double cutoff = 1e-12, norm, res[] = {1, 2, 0}, diag[] = {0, 2, 2}, basis[] = {0, 0, 1},
               partial[9];
        assert(!execute_vector(pool, TRIAL, 3, 1, 1, 2, 8, 0, res, diag, basis, basis, basis,
                               partial, &norm, NULL, &cutoff, NULL, 0));
        assert(fabs(norm - 1) < 1e-12 && res[0] > 0 && res[1] < 0);
        factors(pool, lib);
        release_pool(pool);
    }
    dlclose(lib);
    return 0;
}
