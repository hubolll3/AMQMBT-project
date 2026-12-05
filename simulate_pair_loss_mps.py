#!/usr/bin/env python3
"""MPS-only quantum-trajectory simulation of a 1D Fermi-Hubbard chain with pair loss.

This script ONLY simulates and saves raw MPS snapshots plus jump-event logs.
It does not perform exact calculations, observable analysis, or plotting.
Use analyse_pair_loss_mps.py separately for those tasks.

Local basis: |0>, |up>, |down>, |up down>, with |up down>=c_up^dag c_down^dag|0>.
Open boundaries. Shifted Hubbard interaction:
 H=-t sum_<ij>,s (c^dag_is c_js+h.c.) + U sum_i(n_iup-1/2)(n_idown-1/2)
Pair loss: L_i=sqrt(2 gamma)c_idown c_iup; H_eff contains -i gamma n_iup n_idown.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
from scipy.linalg import expm

I4=np.eye(4,dtype=complex)
CUP=np.zeros((4,4),complex); CUP[0,1]=1.; CUP[2,3]=1.
CDN=np.zeros((4,4),complex); CDN[0,2]=1.; CDN[1,3]=-1.
NUP=CUP.conj().T@CUP; NDN=CDN.conj().T@CDN
DOUB=NUP@NDN; NLOC=NUP+NDN
PARITY=np.diag([1.,-1.,-1.,1.]).astype(complex)
JUMP_LOCAL=CDN@CUP


def initial_mps(N,kind):
    if N<2: raise ValueError('N must be at least 2.')
    if kind=='neel':
        out=[]
        for i in range(N):
            a=np.zeros((1,4,1),complex); a[0,1 if i%2==0 else 2,0]=1.
            out.append(a)
        return out
    if kind in ('singlet','singlet_product'):
        if N%2: raise ValueError('The product-of-singlets state requires even N.')
        pair=np.zeros((4,4),complex); pair[1,2]=1/np.sqrt(2); pair[2,1]=-1/np.sqrt(2)
        u,s,vh=np.linalg.svd(pair,full_matrices=False); keep=int(np.sum(s>1e-14))
        out=[]
        for _ in range(N//2):
            out.append(u[:,:keep].reshape(1,4,keep).copy())
            out.append((s[:keep,None]*vh[:keep]).reshape(keep,4,1).copy())
        return out
    raise ValueError("initial_condition must be 'neel' or 'singlet'.")


def copy_mps(A): return [x.copy() for x in A]

def norm2(A):
    E=np.ones((1,1),complex)
    for a in A: E=np.einsum('ab,asr,bsu->ru',E,a.conj(),a,optimize=True)
    return max(0.,float(E[0,0].real))

def normalize(A):
    q=norm2(A)
    if q<1e-15: raise FloatingPointError('MPS norm became zero.')
    A[0]/=np.sqrt(q)
    return q

def expect(A,ops):
    E=np.ones((1,1),complex)
    for i,a in enumerate(A):
        O=ops.get(i,I4)
        E=np.einsum('ab,asr,st,btu->ru',E,a.conj(),O,a,optimize=True)
    return float(E[0,0].real)

def canon_left(A,bond):
    for i in range(bond):
        x=A[i]; dl,dp,dr=x.shape
        q,r=np.linalg.qr(x.reshape(dl*dp,dr),mode='reduced'); rank=q.shape[1]
        A[i]=q.reshape(dl,dp,rank)
        A[i+1]=np.einsum('ab,bsd->asd',r,A[i+1],optimize=True)

def canon_right(A,bond):
    for i in range(len(A)-1,bond+1,-1):
        x=A[i]; dl,dp,dr=x.shape
        q,r=np.linalg.qr(x.reshape(dl,dp*dr).T,mode='reduced'); rank=q.shape[1]
        A[i]=q.T.reshape(rank,dp,dr)
        A[i-1]=np.einsum('asb,br->asr',A[i-1],r.T,optimize=True)

def one_site(A,i,O): A[i]=np.einsum('st,atb->asb',O,A[i],optimize=True)

def two_site_gate(A,bond,G,D,cut):
    canon_left(A,bond); canon_right(A,bond)
    a,b=A[bond],A[bond+1]; dl,dp,db=a.shape; db2,dp2,dr=b.shape
    if db!=db2 or dp!=dp2: raise RuntimeError('MPS bond mismatch.')
    theta=np.einsum('asb,btc->astc',a,b,optimize=True)
    theta=np.einsum('uvst,lstr->luvr',G.reshape(dp,dp,dp,dp),theta,optimize=True)
    M=theta.reshape(dl*dp,dp*dr); u,s,vh=np.linalg.svd(M,full_matrices=False)
    if len(s)==0 or s[0]<1e-15: raise FloatingPointError('Zero state after two-site SVD.')
    total=float(np.sum(s*s)); keep_cut=max(1,int(np.sum(s>cut*s[0]))); keep=min(D,keep_cut)
    retained=float(np.sum(s[:keep]**2)); dw=max(0.,1.-retained/max(total,1e-300))
    A[bond]=u[:,:keep].reshape(dl,dp,keep); right=s[:keep,None]*vh[:keep]
    # Preserve truncation-step norm; non-Hermitian norm decay is retained separately.
    if retained>0: right*=np.sqrt(total/retained)
    A[bond+1]=right.reshape(keep,dp,dr)
    return dw

def local_hams(t,U,gamma):
    hloc=np.diag([U/4,-U/4,-U/4,U/4-1j*gamma]).astype(complex)
    forward=np.kron(CUP.conj().T@PARITY,CUP)+np.kron(CDN.conj().T@PARITY,CDN)
    hb=-t*(forward+forward.conj().T)
    return hloc,hb

def make_gates(hloc,hb,dt):
    return expm(-1j*hloc*dt/2),expm(-1j*hb*dt/2),expm(-1j*hb*dt)

def tebd_step(A,gates,D,cut):
    gl,ge,go=gates; discarded=[]
    for i in range(len(A)): one_site(A,i,gl)
    for b in range(0,len(A)-1,2): discarded.append(two_site_gate(A,b,ge,D,cut))
    for b in range(1,len(A)-1,2): discarded.append(two_site_gate(A,b,go,D,cut))
    for b in range(0,len(A)-1,2): discarded.append(two_site_gate(A,b,ge,D,cut))
    for i in range(len(A)): one_site(A,i,gl)
    return discarded

def save_mps_snapshots(path,snapshots,times):
    """Save ragged MPS tensors as one flat complex array plus shape/offset tables."""
    nt=len(snapshots); N=len(snapshots[0])
    shapes=np.zeros((nt,N,3),np.int32); offsets=np.zeros((nt,N+1),np.int64)
    blocks=[]; cursor=0
    for it,state in enumerate(snapshots):
        offsets[it,0]=cursor
        for i,Ai in enumerate(state):
            Ai=np.asarray(Ai,dtype=np.complex128); shapes[it,i]=Ai.shape
            blocks.append(Ai.ravel()); cursor+=Ai.size; offsets[it,i+1]=cursor
    flat=np.concatenate(blocks) if blocks else np.empty(0,complex)
    np.savez_compressed(path,times=np.asarray(times),tensors=flat,
                        tensor_shapes=shapes,tensor_offsets=offsets)

def number_tag(x): return f'{x:g}'.replace('-','m').replace('.','p')

def nonexisting_dir(path):
    if not path.exists(): return path
    k=1
    while True:
        candidate=path.with_name(f'{path.name}_run{k:02d}')
        if not candidate.exists(): return candidate
        k+=1


def main(N=8,D=16,N_traj=200,dt=0.01,tmax=2.0,t_hop=1.0,U=8.0,
         gamma=0.5,initial_condition='neel',svd_cutoff=1e-10,seed=12345,
         output_dir='pair_loss_datasets'):
    """Run trajectories; edit arguments here or call main(N=...,D=...,dt=...).

    initial_condition='neel' or 'singlet' (adjacent singlets (0,1),(2,3),...).
    Every time-step MPS is saved, including the initial state at t=0.
    """
    initial_condition=str(initial_condition).lower()
    if initial_condition=='singlet_product': initial_condition='singlet'
    if N<2 or D<1 or N_traj<1: raise ValueError('Require N>=2, D>=1 and N_traj>=1.')
    if dt<=0 or tmax<=0: raise ValueError('dt and tmax must be positive.')
    if min(t_hop,U,gamma,svd_cutoff)<0: raise ValueError('t_hop, U, gamma and cutoff must be nonnegative.')
    if initial_condition not in ('neel','singlet'): raise ValueError("initial_condition must be 'neel' or 'singlet'.")
    if initial_condition=='singlet' and N%2: raise ValueError('Singlet-product initial state requires even N.')

    nsteps=max(1,int(math.ceil(tmax/dt))); dt_actual=float(tmax/nsteps)
    times=np.linspace(0.,tmax,nsteps+1)
    stem=f'pairloss_{initial_condition}_N{N}_D{D}_Ntraj{N_traj}_dt{number_tag(dt_actual)}_seed{seed}'
    dataset_dir=nonexisting_dir(Path(output_dir)/stem); dataset_dir.mkdir(parents=True)
    hloc,hb=local_hams(t_hop,U,gamma)
    gates_full=make_gates(hloc,hb,dt_actual); gates_half=make_gates(hloc,hb,dt_actual/2)
    max_events=N//2
    event_cum=np.zeros((N_traj,len(times)),np.int16)
    event_step=np.zeros_like(event_cum)
    event_times=np.full((N_traj,max_events),np.nan,float)
    event_sites=np.full((N_traj,max_events),-1,np.int16)
    trunc_sum=0.; trunc_max=0.; trunc_n=0; wall_start=time.perf_counter()

    print(f'MPS-only simulation: N={N}, D={D}, N_traj={N_traj}, initial={initial_condition}')
    print(f'dt={dt_actual:g}, tmax={tmax:g}; saving every time step to {dataset_dir.resolve()}')
    for tr in range(N_traj):
        rng=np.random.default_rng(seed+tr*104729)
        A=initial_mps(N,initial_condition); snapshots=[copy_mps(A)]; n_events=0
        for k in range(nsteps):
            # Candidate no-jump evolution; its norm squared gives p(no jump).
            A0=copy_mps(A); dw=tebd_step(A0,gates_full,D,svd_cutoff)
            if dw:
                trunc_sum+=float(np.sum(dw)); trunc_max=max(trunc_max,float(np.max(dw))); trunc_n+=len(dw)
            p0=float(np.clip(norm2(A0),0.,1.)); pjump=float(np.clip(1.-p0,0.,1.))
            did_jump=False
            if pjump>0. and rng.random()<pjump:
                Am=copy_mps(A); dw=tebd_step(Am,gates_half,D,svd_cutoff)
                if dw:
                    trunc_sum+=float(np.sum(dw)); trunc_max=max(trunc_max,float(np.max(dw))); trunc_n+=len(dw)
                normalize(Am)
                rates=np.array([2*gamma*expect(Am,{i:DOUB}) for i in range(N)],float)
                rates=np.maximum(rates,0.); total_rate=float(rates.sum())
                if total_rate>1e-14:
                    site=int(rng.choice(N,p=rates/total_rate))
                    one_site(Am,site,JUMP_LOCAL); normalize(Am)
                    dw=tebd_step(Am,gates_half,D,svd_cutoff)
                    if dw:
                        trunc_sum+=float(np.sum(dw)); trunc_max=max(trunc_max,float(np.max(dw))); trunc_n+=len(dw)
                    normalize(Am); A=Am; did_jump=True
                    if n_events>=max_events: raise RuntimeError('Too many pair-loss events for the initial particle number.')
                    event_times[tr,n_events]=times[k]+dt_actual/2
                    event_sites[tr,n_events]=site; n_events+=1
                else:
                    A=A0; normalize(A)
            else:
                A=A0; normalize(A)
            event_step[tr,k+1]=int(did_jump); event_cum[tr,k+1]=n_events
            snapshots.append(copy_mps(A))

        trajectory_file=dataset_dir/f'pairloss_{initial_condition}_N{N}_traj{tr:05d}_states.npz'
        save_mps_snapshots(trajectory_file,snapshots,times)
        if (tr+1)%max(1,min(10,N_traj))==0 or tr+1==N_traj:
            print(f'  saved trajectory {tr+1}/{N_traj}')
        del snapshots

    prefix=f'pairloss_{initial_condition}_N{N}'
    np.savez_compressed(dataset_dir/f'{prefix}_jump_log.npz',times=times,
        loss_events_cumulative=event_cum,loss_events_per_step=event_step,
        jump_event_times=event_times,jump_event_sites=event_sites)
    elapsed=time.perf_counter()-wall_start
    metadata={
        'format':'MPS pair-loss trajectory dataset','format_version':1,
        'N':int(N),'D':int(D),'N_traj':int(N_traj),'initial_condition':initial_condition,
        't_hop':float(t_hop),'U':float(U),'gamma':float(gamma),'tmax':float(tmax),
        'dt_requested':float(dt),'dt_actual':dt_actual,'n_time_steps':int(nsteps),
        'times_include_t0_and_all_steps':True,'svd_cutoff':float(svd_cutoff),'seed':int(seed),
        'boundary_conditions':'open','local_basis':['empty','up','down','up_down'],
        'interaction':'U*(n_up-1/2)*(n_down-1/2)',
        'jump_operator':'sqrt(2*gamma)*c_down*c_up',
        'jump_time_approximation':'midpoint of selected time interval',
        'state_file_pattern':f'pairloss_{initial_condition}_N{N}_trajXXXXX_states.npz',
        'jump_log_file':f'{prefix}_jump_log.npz',
        'mean_discarded_weight_per_split':trunc_sum/trunc_n if trunc_n else 0.,
        'max_discarded_weight':trunc_max,'number_of_svd_splits':trunc_n,
        'simulation_wall_time_s':elapsed}
    with (dataset_dir/f'{prefix}_metadata.json').open('w',encoding='utf-8') as f: json.dump(metadata,f,indent=2)
    print(f'Finished in {elapsed:.1f} s. Dataset saved to:\n{dataset_dir.resolve()}')
    print('Next: run analyse_pair_loss_mps.py and set DATASET_DIR to this folder.')
    return dataset_dir


if __name__=='__main__':
    # Edit these values, or call main(...) from another Python file/notebook.
    main(N=8,D=16,N_traj=200,dt=0.05,tmax=10.0,t_hop=1.0,U=10.0,
         gamma=10.0,initial_condition='neel',svd_cutoff=1e-10,seed=12345)
