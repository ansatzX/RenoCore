"""Run CPU benchmarks under taskset with JAX_ENABLE_X64=1."""
import os
import resource
import sys
import time
from statistics import median

import numpy as np
import renocore as rc


def workloads():
    for m in (32, 64, 96, 128):
        for name, eq in [('one', 'abc,bdef,lfk,cek->adl'),
                         ('two', 'abc,bdef,fghj,ljk,cehk->adgl')]:
            yield name, m, 4, eq, dict.fromkeys('aclk', m) | dict.fromkeys('bfj', 8)
        if m != 32:
            yield 'gate', m, 4, 'apr,rsb,psqt,abc->qtc', dict.fromkeys('rabc', m)
    for m in (16, 24, 32, 48):
        for d in (3, 4, 5):
            for k in (5, 6):
                eq = 'ab,acdx,cefgs,dhijs,behy' + (',fi' if k == 6 else '') + '->xy'
                yield 'peps'+str(k), m, d, eq, dict.fromkeys('abxy', m) | {'s':2}


def bench(mode, dtype, name, m, d, eq, dims):
    rng = np.random.default_rng(76)
    def make(t):
        shape = tuple(dims.get(i, d) for i in t)
        x = rng.normal(size=shape)
        if dtype == 'complex128':
            x = x + 1j*rng.normal(size=shape)
        return x / np.sqrt(x.size)
    xs = [make(t) for t in eq.split('->')[0].split(',')]
    if name == 'gate':
        xs[2] = np.linalg.qr(xs[2].reshape(16,16))[0].reshape(xs[2].shape)
    repeat = name.startswith('peps')
    if repeat:
        del xs[3]
    flags = tuple(repeat and i == 3 for i in range(eq.count(',')+1))
    def loss(*args):
        args = args[:3]+(args[2],)+args[3:] if repeat else args
        if 'rc' in mode:
            y = contract(eq, *args, conj=flags)
        else:
            y = xp.einsum(eq, *(x.conj() if flag else x for x,flag in zip(args,flags)))
        return (y.conj()*y).real.sum()
    if mode.startswith('jax'):
        import jax
        import jax.numpy as xp
        from renocore.jax import contract
        args = tuple(map(xp.asarray,xs))
        f = jax.jit(jax.value_and_grad(loss, tuple(range(len(args)))))
        def step():
            return jax.block_until_ready(f(*args))
    else:
        import torch as xp
        from renocore.torch import contract
        args = tuple(xp.tensor(x,requires_grad=True) for x in xs)
        xp._dynamo.reset()
        f = xp.compile(loss, fullgraph=True, dynamic=False) if 'jit' in mode else loss
        def step():
            y = f(*args)
            return y, xp.autograd.grad(y,args)
    times = []
    for _ in range(8):
        t = time.perf_counter()
        val, gs = step()
        times.append((time.perf_counter()-t)*1000)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    scalar = lambda z: float(z.detach() if hasattr(z, 'detach') else z)
    print(n,mode,dtype,name,m,d,times[0],median(times[1:]),rss,scalar(val),
          *(scalar(xp.linalg.norm(g)) for g in gs),sep=',',flush=True)


if __name__ == '__main__':
    n = len(os.sched_getaffinity(0))
    rc.configure_default_pool(n)
    for w in workloads():
        if len(sys.argv) < 4 or w[0] in sys.argv[3:]:
            bench(*sys.argv[1:3], *w)
