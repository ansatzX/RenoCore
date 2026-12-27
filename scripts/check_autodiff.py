"""CPU autodiff checks in double precision."""
import os
os.environ['RENOCORE_TRACE_PTRS'] = '1'
import numpy as np
import torch
import jax
import jax.numpy as jnp
import renocore as rc
import renocore.torch as rt
from renocore.jax import contract as jc

jax.config.update("jax_enable_x64", True)
rc.configure_default_pool(len(os.sched_getaffinity(0)))
rng = np.random.default_rng(641)


def check(eq, complex_, frozen):
    terms, out = eq.split('->')
    k = len(terms.split(','))
    flags = tuple(i % 2 == 0 for i in range(k))
    active = tuple(i for i in range(k) if i not in frozen)
    def rand(text):
        shape = (2,)*len(text)
        x = rng.normal(size=shape)
        return (x + 1j*rng.normal(size=shape) if complex_ else x)/2
    xs = tuple(map(rand,terms.split(',')))
    dy = np.asarray(rand(out))
    def marked(args):
        return [a.conj() if b else a for a,b in zip(args,flags)]
    def jrun(native):
        def fn(*a):
            return jnp.einsum(eq,*marked(a)) if native else jc(eq,*a,conj=flags,constants=frozen)
        def loss(*a):
            y = fn(*a)
            return (y*jnp.asarray(dy).conj()).real.sum(), y
        def vjp(*a):
            y, bwd = jax.vjp(fn,*a)
            return y, bwd(jnp.asarray(dy).conj())
        y, v = jax.block_until_ready(jax.jit(vjp)(*ja))
        (_, z), g = jax.block_until_ready(jax.jit(jax.value_and_grad(loss,active,has_aux=True))(*ja))
        if not native:
            pointers(ja, z, g, lambda x:x.unsafe_buffer_pointer())
            assert all(not np.any(v[i]) for i in frozen)
        return (y,*(v[i] for i in active)), (z,*g)
    def pointers(a,y,g,ptr):
        inputs = tuple(map(ptr,a))
        forward = rc.last_trace()[1]
        backward = rc.last_trace(True)[1]
        assert forward == (*inputs,ptr(y)), (eq,forward,inputs,ptr(y))
        assert backward[:k] == inputs and backward[k+1:] == tuple(map(ptr,g)), (eq,backward,inputs,tuple(map(ptr,g)))
    def trun(native, compiled=False, views=False):
        def fn(*a):
            return torch.einsum(eq,*marked(a)) if native else rt.contract(eq,*a,conj=flags,constants=frozen)
        a = tuple(torch.tensor(x,requires_grad=True) for x in xs)
        if views:
            a = tuple((x.transpose(0,1).contiguous().transpose(0,1) if x.ndim>=2 else x).conj() for x in a)
        if compiled:
            torch._dynamo.reset()
            fn = torch.compile(fn, backend="inductor",fullgraph=True,dynamic=False)
        y = fn(*a)
        g = torch.autograd.grad(y,tuple(a[i] for i in active),torch.tensor(dy))
        if not native:
            pointers(a,y,g,lambda x:x.data_ptr())
        return tuple(x.detach().resolve_conj().numpy() for x in (y,*g))
    def error(left,right):
        return max(np.linalg.norm(np.asarray(x)-np.asarray(y))/np.linalg.norm(np.asarray(y))
                   for x,y in zip(left,right))
    ja = tuple(map(jnp.asarray,xs))
    j0,j1 = jrun(True)
    j2,j3 = jrun(False)
    t = trun(True)
    jt = (t[0],*(g.conj() for g in t[1:]))
    errors = [error(j,jt) for j in (j0,j1,j2,j3)]
    for views in (False,True):
        ref = trun(True,views=views)
        for compiled in (False,True):
            errors.append(error(trun(False,compiled,views),ref))
    assert max(errors)<1e-14, errors
    plan = rc.compile_contract(eq,tuple(x.shape for x in xs),xs[0].dtype,conj=flags,constants=frozen)
    args = [torch.tensor(x,requires_grad=i in active) for i,x in enumerate(xs)]
    torch.library.opcheck(torch.ops.renocore.contract_forward.default,(plan.plan_id,args))
    dt = np.clongdouble if complex_ else np.longdouble
    extended = [x.astype(dt) for x in xs]
    def loss(a):
        y = np.einsum(eq,*marked(a),optimize=False)
        return np.sum((y*dy.astype(dt).conj()).real)
    diffs = []
    for i,g in zip(active,j3[1:]):
        for phase in ([1,1j] if complex_ else [1]):
            u = rng.normal(size=xs[i].shape)
            u = (phase*u/np.linalg.norm(u)).astype(dt)
            exact = (np.asarray(g)*u).real.sum()
            def evaluate(h):
                a = extended.copy()
                a[i] = a[i]+h*u
                return loss(a)
            def central(h):
                return (evaluate(h)-evaluate(-h))/(2*h)
            h = np.longdouble('1e-4')
            diff = abs((4*central(h/2)-central(h))/3-exact)
            diffs.append((diff,diff/abs(exact)))
    da,dr = np.max(diffs,axis=0)
    print(eq,xs[0].dtype,len(diffs),max(errors),float(da),float(dr),flush=True)
    assert max(da,dr)<1e-11


if __name__ == '__main__':
    for cx in (False,True):
        for eq,freeze in [('ii->',()),('ij,jk->ik',()),('iij,jk,kl->il',(0,2)),
                          ('ia,ib,ic,id->abcd',()),('abc,bdef,fghj,ljk,cehk->adgl',(0,3))]:
            check(eq,cx,freeze)

    # Frozen slots past bit 63 must contribute no gradient.
    for count in (65, 128):
        eq = ','.join(['i']*count)+'->i'
        def jloss(x):
            return jc(eq, *([x]*count), constants=(count-1,), optimize=False).sum()
        def tloss(x):
            return rt.contract(eq, *([x]*count), constants=(count-1,), optimize=False).sum()
        assert (jax.jit(jax.grad(jloss))(jnp.ones(2)) == count-1).all()
        x = torch.ones(2, dtype=torch.float64, requires_grad=True)
        torch._dynamo.reset()
        y = torch.compile(tloss, fullgraph=True, dynamic=False)(x)
        assert (torch.autograd.grad(y,x)[0] == count-1).all()
        print('large',count,'passed')
