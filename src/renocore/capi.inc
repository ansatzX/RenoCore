#include "renocore_capi.h"
#include <string.h>

const RenoCoreCAPI *renocore_c_api(void) {
    static const RenoCoreCAPI table = {
        RENOCORE_CAPI_VERSION, sizeof(RenoCoreCAPI), rc_plan_get_meta,
        rc_execute_forward, rc_execute_backward, rc_last_trace
    };
    return &table;
}

#include "xla_ffi_c_api.h"

static XLA_FFI_Error *ffi_bad(XLA_FFI_CallFrame *frame, const char *message) {
    XLA_FFI_Error_Create_Args args = {
        XLA_FFI_Error_Create_Args_STRUCT_SIZE, NULL, message,
        XLA_FFI_Error_Code_INVALID_ARGUMENT
    };
    return frame->api->XLA_FFI_Error_Create(&args);
}

static int ffi_scalar(const XLA_FFI_Attrs *a, const char *name, uint64_t *value) {
    if (!a->names || !a->attrs || !a->types) return 0;
    for (int64_t i = 0; i < a->size; ++i) {
        const XLA_FFI_ByteSpan *key = a->names[i];
        if (!key || !key->ptr || key->len != strlen(name) ||
            memcmp(key->ptr, name, key->len)) continue;
        if (a->types[i] != XLA_FFI_AttrType_SCALAR) return 0;
        const XLA_FFI_Scalar *s = a->attrs[i];
        if (!s || !s->value || (s->dtype != XLA_FFI_DataType_S64 &&
                                 s->dtype != XLA_FFI_DataType_U64)) return 0;
        memcpy(value, s->value, sizeof(*value));
        return 1;
    }
    return 0;
}

static void *ffi_data(const XLA_FFI_Buffer *b, size_t unit, size_t n, const int64_t *dims) {
    if (!b || b->struct_size < XLA_FFI_Buffer_STRUCT_SIZE ||
        b->dtype != (unit == 8 ? XLA_FFI_DataType_F64 : XLA_FFI_DataType_C128) ||
        b->rank != (int64_t)n || (n && (!b->dims || memcmp(dims, b->dims, n * sizeof(*dims)))))
        return NULL;
    return b->data;
}

static XLA_FFI_Error *ffi_run(XLA_FFI_CallFrame *f, int backward) {
    if (f->extension_start && f->extension_start->type == XLA_FFI_Extension_Metadata) {
        XLA_FFI_Metadata_Extension *ext = (XLA_FFI_Metadata_Extension *)f->extension_start;
        if (ext->extension_base.struct_size < XLA_FFI_Metadata_Extension_STRUCT_SIZE ||
            !ext->metadata || ext->metadata->struct_size < XLA_FFI_Metadata_STRUCT_SIZE)
            return ffi_bad(f, "RenoCore: truncated metadata");
        XLA_FFI_Metadata *meta = ext->metadata;
        meta->api_version = (XLA_FFI_Api_Version){sizeof(XLA_FFI_Api_Version), NULL, 0, 1};
        meta->traits = 0;
        if (meta->struct_size >= offsetof(XLA_FFI_Metadata, state_type_id) + sizeof(int64_t))
            meta->state_type_id = 0;
        return NULL;
    }
    uint64_t id, mask = 0;
    size_t k, unit, rank, count = 0;
    const int64_t *shape, *const *shapes;
    const size_t *ranks;
    const void *in[64];
    void *out[64];
    if (f->struct_size < XLA_FFI_CallFrame_STRUCT_SIZE ||
        f->stage != XLA_FFI_ExecutionStage_EXECUTE ||
        !ffi_scalar(&f->attrs, "plan_id", &id) ||
        (backward && !ffi_scalar(&f->attrs, "active_mask", &mask)) ||
        rc_plan_get_meta(id, &k, &unit, &rank, &shape, &ranks, &shapes) ||
        !k || k > 64 || (k < 64 && (mask >> k)) ||
        f->args.size != (int64_t)k + backward || !f->args.types || !f->args.args ||
        !f->rets.types || !f->rets.rets)
        return ffi_bad(f, "RenoCore: invalid frame or stale contraction plan");
    for (size_t i = 0; i < k; ++i) {
        if (f->args.types[i] != XLA_FFI_ArgType_BUFFER ||
            !(in[i] = ffi_data(f->args.args[i], unit, ranks[i], shapes[i])))
            return ffi_bad(f, "RenoCore: input dtype or shape mismatch");
        if ((mask >> i) & 1) {
            if ((int64_t)count >= f->rets.size || f->rets.types[count] != XLA_FFI_RetType_BUFFER ||
                !(out[count] = ffi_data(f->rets.rets[count], unit, ranks[i], shapes[i])))
                return ffi_bad(f, "RenoCore: invalid gradient result");
            ++count;
        }
    }
    int status;
    if (backward) {
        void *dy;
        if ((int64_t)count != f->rets.size || f->args.types[k] != XLA_FFI_ArgType_BUFFER ||
            !(dy = ffi_data(f->args.args[k], unit, rank, shape)))
            return ffi_bad(f, "RenoCore: invalid cotangent");
        status = rc_execute_backward(id, 0, mask, k, in, NULL, 0, dy, NULL, count, out);
    } else {
        if (f->rets.size != 1 || f->rets.types[0] != XLA_FFI_RetType_BUFFER ||
            !(out[0] = ffi_data(f->rets.rets[0], unit, rank, shape)))
            return ffi_bad(f, "RenoCore: output dtype or shape mismatch");
        status = rc_execute_forward(id, k, in, NULL, 0, out[0]);
    }
    if (status == -3 || status == -7 || status == -6) {
        XLA_FFI_Error_Create_Args args = {XLA_FFI_Error_Create_Args_STRUCT_SIZE, NULL,
            status == -7 ? "RenoCore: pool cannot cross fork" :
            status == -6 ? "RenoCore: contraction workspace allocation failed" :
                           "RenoCore: pool closed",
            status == -6 ? XLA_FFI_Error_Code_RESOURCE_EXHAUSTED :
                           XLA_FFI_Error_Code_FAILED_PRECONDITION};
        return f->api->XLA_FFI_Error_Create(&args);
    }
    return status ? ffi_bad(f, "RenoCore: execution failed") : NULL;
}

XLA_FFI_Error *renocore_xla_forward(XLA_FFI_CallFrame *frame) { return ffi_run(frame, 0); }
XLA_FFI_Error *renocore_xla_backward(XLA_FFI_CallFrame *frame) { return ffi_run(frame, 1); }
