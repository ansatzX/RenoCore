// XLA handler harness for ctypes and standalone sanitizers.
#ifdef RENOCORE_STANDALONE
#include "../src/renocore/pool.c"
#else
#include "xla_ffi_c_api.h"
#endif

struct XLA_FFI_Error {
    int status;
};

static XLA_FFI_Error *report(XLA_FFI_Error_Create_Args *args) {
    static _Thread_local XLA_FFI_Error error;
    if (args->struct_size != XLA_FFI_Error_Create_Args_STRUCT_SIZE || !args->message)
        error.status = -1;
    else
        error.status = args->errc;
    return &error;
}

int mock_call(XLA_FFI_Handler *handler, uint64_t id, int backward, uint64_t mask, int fault,
              int64_t n, int dtype, void **ptr) {
    XLA_FFI_Api api = {.struct_size = XLA_FFI_Api_STRUCT_SIZE, .XLA_FFI_Error_Create = report};
    int64_t dims[] = {n, n}, malformed[] = {n, n + 1};
    XLA_FFI_Buffer bufs[6];
    for (int i = 0; i < 6; ++i)
        bufs[i] = (XLA_FFI_Buffer){XLA_FFI_Buffer_STRUCT_SIZE, NULL, dtype, ptr[i], 2, dims};
    XLA_FFI_ArgType at[] = {1, 1, 1};
    XLA_FFI_RetType rt[] = {1, 1};
    void *args[] = {&bufs[0], &bufs[1], &bufs[2]};
    void *rets[] = {&bufs[backward ? ((mask & 1) ? 4 : 5) : 3], &bufs[5]};
    XLA_FFI_ByteSpan key[] = {{"active_mask", 11}, {"plan_id", 7}};
    XLA_FFI_ByteSpan *names[] = {&key[0], &key[1]};
    XLA_FFI_AttrType types[] = {XLA_FFI_AttrType_SCALAR, XLA_FFI_AttrType_SCALAR};
    XLA_FFI_Scalar values[] = {{XLA_FFI_DataType_S64, &mask}, {XLA_FFI_DataType_U64, &id}};
    void *attrs[] = {&values[0], &values[1]};
    int offset = !backward;
    XLA_FFI_CallFrame f = {.struct_size = XLA_FFI_CallFrame_STRUCT_SIZE,
                           .api = &api,
                           .stage = XLA_FFI_ExecutionStage_EXECUTE,
                           .args = {XLA_FFI_Args_STRUCT_SIZE, NULL, 2 + backward, at, args},
                           .rets = {XLA_FFI_Rets_STRUCT_SIZE, NULL,
                                    backward ? ((mask & 1) + ((mask >> 1) & 1)) : 1, rt, rets},
                           .attrs = {XLA_FFI_Attrs_STRUCT_SIZE, NULL, 1 + backward, types + offset,
                                     names + offset, attrs + offset}};
    XLA_FFI_Buffer *result = rets[0];
    XLA_FFI_Metadata metadata = {.struct_size = XLA_FFI_Metadata_STRUCT_SIZE, .state_type_id = 42};
    XLA_FFI_Metadata_Extension ext = {
        {XLA_FFI_Metadata_Extension_STRUCT_SIZE, XLA_FFI_Extension_Metadata, NULL}, &metadata};
    switch (fault) {
    case 1:
        bufs[0].dims = malformed;
        break;
    case 2:
        bufs[1].rank++;
        break;
    case 3:
        bufs[1].dtype = XLA_FFI_DataType_F32;
        break;
    case 4:
        result->dims = malformed;
        break;
    case 5:
        result->rank--;
        break;
    case 6:
        result->dtype = XLA_FFI_DataType_S64;
        break;
    case 7:
        f.stage = XLA_FFI_ExecutionStage_PREPARE;
        break;
    case 8:
        f.struct_size--;
        break;
    case 9:
        f.args.size--;
        break;
    case 10:
        f.rets.size--;
        break;
    case 11:
        bufs[0].data = NULL;
        break;
    case 12:
        bufs[1].struct_size--;
        break;
    case 13:
        types[1] = XLA_FFI_AttrType_ARRAY;
        break;
    case 14:
        values[1].dtype = XLA_FFI_DataType_F64;
        break;
    case 15:
        key[1].len--;
        break;
    case 16:
        at[0] = 0;
        break;
    case 17:
        rt[0] = 0;
        break;
    case 18:
        result->data = bufs[0].data;
        break;
    case 19:
        bufs[2].dims = malformed;
        break;
    case 20:
        bufs[2].rank--;
        break;
    case 21:
        bufs[2].dtype = XLA_FFI_DataType_F32;
        break;
    case 22:
        key[0].len--;
        break;
    case 23:
        bufs[5].data = bufs[4].data;
        break;
    case 24:
        f.extension_start = &ext.extension_base;
        metadata.struct_size--;
        break;
    case 25:
        f.extension_start = &ext.extension_base;
        break;
    case 26:
        f.extension_start = &ext.extension_base;
        metadata.struct_size = sizeof(metadata);
        break;
    }
    XLA_FFI_Error *error = handler(&f);
    if (error)
        return error->status;
    if (fault >= 25 &&
        (metadata.api_version.major_version != 0 || metadata.api_version.minor_version != 1 ||
         metadata.state_type_id != (fault == 25 ? 42 : 0)))
        return -2;
    return 0;
}

#ifdef RENOCORE_STANDALONE
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <sys/wait.h>

static void *symbol(void *lib, const char *name) {
    char scoped[80];
    snprintf(scoped, sizeof(scoped), "scipy_%s", name);
    void *fn = dlsym(lib, scoped);
    if (!fn)
        fn = dlsym(lib, name);
    assert(fn);
    return fn;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(lib);
    const RenoCoreCAPI *api = renocore_c_api();
    assert(api->abi_version == RENOCORE_CAPI_VERSION && api->struct_size == sizeof(*api));
    for (int pass = 0; pass < 4; ++pass) {
        Pool *pool = create_pool(2, (DG)symbol(lib, "cblas_dgemm"),
                                 (ZG)symbol(lib, "cblas_zgemm"), NULL, 0);
        assert(pool);
        // Two 2x2 operands for ij,jk->ik, then the contraction pair.
        const int64_t code[] = {2, 0, 2, 1, 2, 2, 1, 2, 2, 2, 2, 0, 2, 0, 1};
        uint64_t id = rc_plan_create(rc_pool_token(pool, 0), 2, 8, 0, 3, code,
                                     sizeof(code) / sizeof(*code));
        assert(id);
        double x[6][4] = {{1, 2, 3, 4}, {1, 0, 0, 1}, {1, 0, 0, 1}};
        void *ptrs[] = {x[0], x[1], x[2], x[3], x[4], x[5]};
        if (!pass) {
            pid_t child = fork();
            assert(child >= 0);
            if (!child) {
                alarm(10);
                assert(!rc_pool_token(pool, 1));
                assert(!rc_pool_acquire(pool->pool_id));
                assert(mock_call(renocore_xla_forward, id, 0, 3, 0, 2, 12, ptrs) == 9);
                park_pool(pool);
                release_pool(pool);
                Pool *fresh = create_pool(2, pool->real, pool->imag, NULL, 0);
                assert(fresh && fresh->pool_id != pool->pool_id);
                assert(fresh->lanes[0].cpu == pool->lanes[0].cpu);
                uint64_t next = rc_plan_create(rc_pool_token(fresh, 0), 2, 8, 0, 3, code,
                                               sizeof(code) / sizeof(*code));
                assert(next && next != id);
                assert(!mock_call(renocore_xla_forward, next, 0, 3, 0, 2, 12, ptrs));
                assert(!rc_plan_unregister(next));
                release_pool(fresh);
                _exit(0);
            }
            int status;
            assert(waitpid(child, &status, 0) == child);
            assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        }
        assert(!mock_call(renocore_xla_forward, id, 0, 3, 0, 2, 12, ptrs));
        assert(!mock_call(renocore_xla_backward, id, 1, 3, 0, 2, 12, ptrs));
        for (int i = 0; i < 4; i++) {
            assert(x[3][i] == x[0][i] && x[4][i] == x[1][i]);
            assert(x[5][i] == x[0][(i % 2) * 2 + i / 2]);
        }
        const void *inputs[] = {x[0], x[1]};
        assert(!api->execute_forward(id, 2, inputs, NULL, 0, x[3]));
        assert(!api->execute_backward(id, 1, 3, 2, inputs, NULL, 0, x[2], NULL, 2, ptrs + 4));
        release_pool(pool);
        assert(mock_call(renocore_xla_forward, id, 0, 3, 0, 2, 12, ptrs) == 9);
        assert(!rc_plan_unregister(id));
        assert(mock_call(renocore_xla_forward, id, 0, 3, 0, 2, 12, ptrs) == 3);
    }
    dlclose(lib);
    return 0;
}
#endif
