# ================================================================================================
# HanoiQ-Intent | qsim.py
# BỘ MÔ PHỎNG MẠCH LƯỢNG TỬ (véc-tơ trạng thái, NumPy): H, RY, RZ, CNOT, IsingZZ, đo <Z> (không chạy trực tiếp)
# ================================================================================================
import numpy as np
def _v(psi,k,n):
    return psi.reshape(psi.shape[0], 2**k, 2, 2**(n-1-k))
def ry(psi,k,th,n):
    th=np.asarray(th); c=np.cos(th/2); s=np.sin(th/2)
    if c.ndim: c=c[:,None,None]; s=s[:,None,None]
    v=_v(psi,k,n); out=np.empty_like(v)
    out[:,:,0]=c*v[:,:,0]-s*v[:,:,1]; out[:,:,1]=s*v[:,:,0]+c*v[:,:,1]
    return out.reshape(psi.shape)
def rz(psi,k,th,n):
    v=_v(psi,k,n); out=np.empty_like(v)
    out[:,:,0]=np.exp(-0.5j*th)*v[:,:,0]; out[:,:,1]=np.exp(0.5j*th)*v[:,:,1]
    return out.reshape(psi.shape)
def had(psi,k,n):
    v=_v(psi,k,n); out=np.empty_like(v); r=1/np.sqrt(2)
    out[:,:,0]=r*(v[:,:,0]+v[:,:,1]); out[:,:,1]=r*(v[:,:,0]-v[:,:,1])
    return out.reshape(psi.shape)
_perm={}
def cnot(psi,c,t,n):
    key=(c,t,n)
    if key not in _perm:
        idx=np.arange(2**n); cb=(idx>>(n-1-c))&1
        _perm[key]=np.where(cb==1, idx^(1<<(n-1-t)), idx)
    return psi[:,_perm[key]]
def zsign(n):
    idx=np.arange(2**n)
    return np.stack([1-2*((idx>>(n-1-k))&1) for k in range(n)]).astype(float)
def dry(g,psi,k,n):
    v=_v(psi,k,n); gv=_v(g,k,n)
    return np.real(np.conj(gv[:,:,0])*(-v[:,:,1])+np.conj(gv[:,:,1])*v[:,:,0]).sum(axis=(1,2))
def drz(g,psi,k,n):
    v=_v(psi,k,n); gv=_v(g,k,n)
    return np.imag(np.conj(gv[:,:,0])*v[:,:,0]-np.conj(gv[:,:,1])*v[:,:,1]).sum(axis=(1,2))

_zz={}
def zzdiag(a,b,n):
    if (a,b,n) not in _zz:
        z=zsign(n); _zz[(a,b,n)]=z[a]*z[b]
    return _zz[(a,b,n)]
def circuit_ops(n, L, reupload, entangler='cnot', use_rz=True):
    ops=[('H',k) for k in range(n)]
    for l in range(L):
        if l==0 or reupload: ops+= [('E',k,l) for k in range(n)]
        if entangler=='zz':
            ops+= [('P',k,(k+1)%n,l) for k in range(n)]
            if use_rz: ops+= [('Z',k,l) for k in range(n)]
            ops+= [('Y',k,l) for k in range(n)]
        else:
            ops+= [('Y',k,l) for k in range(n)]
            if use_rz: ops+= [('Z',k,l) for k in range(n)]
            if entangler=='cnot': ops+= [('C',k,(k+1)%n) for k in range(n)]
    return ops
def forward(ops, ang, cw, n):
    B=ang.shape[0]; psi=np.zeros((B,2**n),complex); psi[:,0]=1
    for op in ops:
        if op[0]=='H': psi=had(psi,op[1],n)
        elif op[0]=='E': psi=ry(psi,op[1],ang[:,op[2],op[1]],n)
        elif op[0]=='Y': psi=ry(psi,op[1],cw[op[2],op[1],0],n)
        elif op[0]=='Z': psi=rz(psi,op[1],cw[op[2],op[1],1],n)
        elif op[0]=='P': psi=psi*np.exp(-0.5j*cw[op[3],op[1],2]*zzdiag(op[1],op[2],n))
        else: psi=cnot(psi,op[1],op[2],n)
    q=(np.abs(psi)**2)@zsign(n).T
    return psi,q
def backward(ops, ang, cw, n, psi, dq):
    g=(dq@zsign(n))*psi
    dang=np.zeros_like(ang); dcw=np.zeros_like(cw)
    for op in reversed(ops):
        if op[0]=='H': psi=had(psi,op[1],n); g=had(g,op[1],n)
        elif op[0]=='E':
            k,l=op[1],op[2]; dang[:,l,k]=dry(g,psi,k,n)
            psi=ry(psi,k,-ang[:,l,k],n); g=ry(g,k,-ang[:,l,k],n)
        elif op[0]=='Y':
            k,l=op[1],op[2]; dcw[l,k,0]=dry(g,psi,k,n).sum()
            psi=ry(psi,k,-cw[l,k,0],n); g=ry(g,k,-cw[l,k,0],n)
        elif op[0]=='Z':
            k,l=op[1],op[2]; dcw[l,k,1]=drz(g,psi,k,n).sum()
            psi=rz(psi,k,-cw[l,k,1],n); g=rz(g,k,-cw[l,k,1],n)
        elif op[0]=='P':
            a,b,l=op[1],op[2],op[3]; zz=zzdiag(a,b,n)
            dcw[l,a,2]=np.imag(np.conj(g)*zz*psi).sum()
            ph=np.exp(0.5j*cw[l,a,2]*zz); psi=psi*ph; g=g*ph
        else: psi=cnot(psi,op[1],op[2],n); g=cnot(g,op[1],op[2],n)
    return dang,dcw
