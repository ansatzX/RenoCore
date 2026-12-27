# RenoCore

RenoCore is a C11 execution engine for tensor networks on Linux CPUs.
It handles dense, differentiable and block-sparse contractions, batched
matrix factorizations, and Lanczos and Davidson subspace iterations.
Python loads one CPython ABI-independent shared library through `ctypes`.
Building it requires no BLAS headers, C++ compiler, JAX or PyTorch.

## Design

- **Operator fusion and reusable plans.** RenoCore plans a contraction tree
  and its reverse pass ahead of execution. It keeps Krylov steps and Davidson
  vector updates in C and reuses scratch space across calls. Block operators
  share common products, fuse successive multiplies in worker-local buffers
  for L2 locality and use inline kernels for tiny real blocks. Compared with
  separate NumPy or eager PyTorch calls, this reduces Python dispatch,
  temporary allocations and explicit transpose copies.

- **Core affinity and synchronization.** The default pool pins persistent
  pthreads to separate physical cores within the process affinity mask.
  Each worker calls single-threaded BLAS and LAPACK. Atomic barriers spin
  briefly before parking. This keeps small tasks close to cached data and
  avoids nested thread teams and repeated fork–join overhead. Fixed work
  partitions keep reductions in a stable order for a given worker count.
  Set `RENOCORE_PIN=0` to disable pinning.

- **Changing bond dimensions.** A sweep can visit a different tensor shape
  at every site. A shape-specialized JAX program may need a new XLA executable
  for each shape. Native RenoCore plans update the operation sequence and
  buffer offsets without generating machine code. Small plans can take
  microseconds to prepare. An enclosing JIT may still recompile.

- **Framework integration.** For first-order differentiation on CPU,
  `renocore.jax` uses XLA typed FFI and `renocore.torch` uses `torch.library`.
  Both pass compatible buffers directly to the same C kernels without a
  copy or a separate C++ extension. Enable x64 in JAX.

## Installation & Runtime

Install a wheel or compile for the current CPU with a C11 compiler.

```sh
pip install renocore
RENOCORE_NATIVE=1 pip install --no-cache-dir --no-binary renocore renocore
```

Use Python 3.9+ on 64-bit Linux with glibc and `float64` or `complex128` data.
Set `OPENBLAS_NUM_THREADS=1` before starting Python and keep the LP64 pthreads
OpenBLAS library loaded by NumPy or SciPy single-threaded throughout execution.
Create a new pool after a fork.
