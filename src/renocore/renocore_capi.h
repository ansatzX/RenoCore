#pragma once
#include <stdint.h>
#include <stddef.h>
#define RENOCORE_CAPI_VERSION 1
#define RENOCORE_CAPSULE_NAME "renocore._C_API"

/* NULL element strides indicate C-contiguous storage in both directions. */
typedef struct RenoCoreCAPI {
    uint32_t abi_version;          /* == RENOCORE_CAPI_VERSION */
    uint32_t struct_size;          /* == sizeof(RenoCoreCAPI) */
    int (*plan_get_meta)(
        uint64_t plan_id,
        size_t *num_inputs,
        size_t *unit_bytes,
        size_t *out_rank,
        const int64_t **out_shape,
        const size_t **in_ranks,
        const int64_t *const **in_shapes
    );
    int (*execute_forward)(
        uint64_t plan_id,
        size_t num_inputs,
        const void *const *inputs,
        const int64_t *const *in_elem_strides,
        uint64_t conj_override_mask,
        void *output
    );
    int (*execute_backward)(
        uint64_t plan_id,
        int sigma,                             /* 0 = JAX bilinear, 1 = Torch Hermitian */
        uint64_t active_mask,
        size_t num_inputs,
        const void *const *inputs,
        const int64_t *const *in_elem_strides,
        uint64_t conj_override_mask,
        const void *grad_out,
        const int64_t *grad_out_elem_strides,
        size_t num_grads,
        void *const *grad_inputs
    );
    int (*last_trace)(
        int is_backward,
        uint64_t *call_count,
        uintptr_t *ptrs_out,
        size_t max_ptrs
    );
} RenoCoreCAPI;
