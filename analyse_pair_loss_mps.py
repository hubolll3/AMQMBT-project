#!/usr/bin/env python3
"""Analyse an MPS pair-loss dataset created by simulate_pair_loss_mps.py.

This script reads saved MPS snapshots, calculates observables, saves the
trajectory-resolved and ensemble data, and makes plots. It performs no
simulation and no exact calculations.

Edit DATASET_DIR or call main(dataset_dir=...). Site indices are 0-based.
Set pairs='all' to plot every distinct site pair, or pass e.g.
[(0, 1), (0, 7), (2, 5)].
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

I4=np.eye(4,dtype=complex)
CUP=np.zeros((4,4),complex); CUP[0,1]=1.; CUP[2,3]=1.
CDN=np.zeros((4,4),complex); CDN[0,2]=1.; CDN[1,3]=-1.
NUP=CUP.conj().T@CUP; NDN=CDN.conj().T@CDN
DOUB=NUP@NDN; NLOC=NUP+NDN
SZ=.5*(NUP-NDN)
SP=CUP.conj().T@CDN; SM=CDN.conj().T@CUP
PSINGLE=NUP+NDN-2*DOUB


def expect(A,ops):
    """Expectation of a product of local operators on an MPS."""
    E=np.ones((1,1),complex)
    for i,a in enumerate(A):
        O=ops.get(i,I4)
        E=np.einsum('ab,asr,st,btu->ru',E,a.conj(),O,a,optimize=True)
    return float(E[0,0].real)


def restore_mps_from_arrays(flat,shapes,offsets):
    """Reconstruct one MPS snapshot from arrays already loaded from disk."""
    tensors=[]
    for site in range(len(shapes)):
        lo=int(offsets[site]); hi=int(offsets[site+1])
        tensors.append(flat[lo:hi].reshape(tuple(int(x) for x in shapes[site])).copy())
    return tensors


def calculate_observables(A):
    """Calculate all-site spin and occupancy matrices for a single MPS."""
    N=len(A)
    particle_number=sum(expect(A,{i:NLOC}) for i in range(N))
    single=np.array([expect(A,{i:PSINGLE}) for i in range(N)],dtype=float)
    corr=np.zeros((N,N),dtype=float)
    cond_prob=np.zeros((N,N),dtype=float)

    # For i=j, S_i^2=(3/4) P_i^(1); the pair condition is simply P_i^(1).
    for i in range(N):
        corr[i,i]=0.75*single[i]
        cond_prob[i,i]=single[i]
        for j in range(i+1,N):
            pij=expect(A,{i:PSINGLE,j:PSINGLE})
            cij=expect(A,{i:SZ,j:SZ})
            cij+=0.5*expect(A,{i:SP,j:SM})
            cij+=0.5*expect(A,{i:SM,j:SP})
            corr[i,j]=corr[j,i]=cij
            cond_prob[i,j]=cond_prob[j,i]=pij

    # S_total^2 = sum_{i,j} <S_i . S_j>, including diagonal S_i^2 terms.
    s2_total=float(np.sum(corr))
    return particle_number,single,corr,cond_prob,s2_total


def mean_sem(values,axis=0):
    mean=np.mean(values,axis=axis)
    n=values.shape[axis]
    if n>1:
        sem=np.std(values,axis=axis,ddof=1)/np.sqrt(n)
    else:
        sem=np.zeros_like(mean,dtype=float)
    return mean,sem


def choose_pairs(pairs,N):
    if isinstance(pairs,str) and pairs.lower()=='all':
        selected=[(i,j) for i in range(N) for j in range(i+1,N)]
    elif pairs is None:
        # A few useful default comparisons. Change this list or pass pairs=...
        selected=[(0,1),(0,N-1),(N//2-1,N//2)]
        selected=list(dict.fromkeys(selected))
    else:
        selected=[tuple(map(int,pair)) for pair in pairs]
    for i,j in selected:
        if i<0 or j<0 or i>=N or j>=N or i==j:
            raise ValueError(f'Invalid site pair {(i,j)} for N={N}; use distinct 0-based indices.')
    return selected


def save_plot(fig,path_base):
    #fig.savefig(path_base.with_suffix('.png'),dpi=200,bbox_inches='tight')
    fig.savefig(path_base.with_suffix('.pdf'),bbox_inches='tight')
    plt.close(fig)


def plot_pair_timeseries(times,mean,sem,pairs,outdir,prefix,quantity,ylabel):
    fig,ax=plt.subplots(figsize=(9,5.8))
    for i,j in pairs:
        y=mean[:,i,j]; e=sem[:,i,j]
        ax.plot(times,y,lw=1.8,label=f'({i},{j})')
        ax.fill_between(times,y-e,y+e,alpha=.14)
    ax.set_xlabel('Time'); ax.set_ylabel(ylabel)
    ax.set_title(quantity); ax.grid(alpha=.25)
    ax.legend(title='Sites (0-based)',fontsize=8,ncol=2)
    fig.tight_layout(); save_plot(fig,outdir/f'{prefix}_{quantity.lower().replace(" ","_")}')


def plot_matrix(matrix,path_base,title,cbar_label):
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(matrix,origin='lower',aspect='equal',cmap='viridis')
    ax.set_xlabel('Site j'); ax.set_ylabel('Site i'); ax.set_title(title)
    ax.set_xticks(range(matrix.shape[0])); ax.set_yticks(range(matrix.shape[0]))
    fig.colorbar(im,ax=ax,label=cbar_label)
    fig.tight_layout(); save_plot(fig,path_base)


def main(dataset_dir=None,pairs=None,make_all_pair_lines=False):
    """Analyse a dataset directory. `pairs` accepts 0-based pairs or 'all'."""
    if dataset_dir is None:
        root=Path('pair_loss_datasets')
        candidates=[p for p in root.glob('pairloss_*') if p.is_dir()]
        if not candidates:
            raise FileNotFoundError(
                "No dataset directory found in ./pair_loss_datasets. "
                "Set dataset_dir in main(...) to the folder created by the simulation."
            )
        dataset_dir=max(candidates,key=lambda p:p.stat().st_mtime)
    dataset_dir=Path(dataset_dir)
    metadata_files=list(dataset_dir.glob('*_metadata.json'))
    if not metadata_files:
        raise FileNotFoundError(f'No *_metadata.json found in {dataset_dir}')
    with metadata_files[0].open('r',encoding='utf-8') as f:
        metadata=json.load(f)

    N=int(metadata['N']); ntraj=int(metadata['N_traj'])
    initial=metadata['initial_condition']; times=None
    prefix=f'pairloss_{initial}_N{N}'
    jump_file=dataset_dir/metadata['jump_log_file']
    if not jump_file.is_file(): raise FileNotFoundError(f'Missing jump log: {jump_file}')
    with np.load(jump_file,allow_pickle=False) as jdata:
        times=jdata['times'].astype(float)
        loss_events=jdata['loss_events_cumulative'].astype(np.int16)
        loss_events_step=jdata['loss_events_per_step'].astype(np.int16)
        jump_event_times=jdata['jump_event_times'].astype(float)
        jump_event_sites=jdata['jump_event_sites'].astype(np.int16)

    ntime=len(times)
    selected_pairs=choose_pairs('all' if make_all_pair_lines else pairs,N)
    # Trajectory-resolved arrays: [trajectory,time,...].
    particle_number=np.zeros((ntraj,ntime),float)
    single_occ=np.zeros((ntraj,ntime,N),float)
    spin_corr=np.zeros((ntraj,ntime,N,N),float)
    conditioning_prob=np.zeros((ntraj,ntime,N,N),float)
    s2_total=np.zeros((ntraj,ntime),float)

    print(f'Analysing {dataset_dir} ({ntraj} trajectories, {ntime} time points).')
    for tr in range(ntraj):
        state_file=dataset_dir/f'pairloss_{initial}_N{N}_traj{tr:05d}_states.npz'
        if not state_file.is_file(): raise FileNotFoundError(f'Missing trajectory file: {state_file}')
        with np.load(state_file,allow_pickle=False) as saved:
            state_times=saved['times']
            if len(state_times)!=ntime or not np.allclose(state_times,times):
                raise ValueError(f'Time grid mismatch in {state_file.name}')
            flat=saved['tensors']
            shapes=saved['tensor_shapes']
            offsets=saved['tensor_offsets']
            for it in range(ntime):
                A=restore_mps_from_arrays(flat,shapes[it],offsets[it])
                n_part,one_occ,corr,pcond,s2=calculate_observables(A)
                particle_number[tr,it]=n_part
                single_occ[tr,it]=one_occ
                spin_corr[tr,it]=corr
                conditioning_prob[tr,it]=pcond
                s2_total[tr,it]=s2
        if (tr+1)%max(1,min(10,ntraj))==0 or tr+1==ntraj:
            print(f'  analysed trajectory {tr+1}/{ntraj}')

    # Ensemble averages use equal trajectory weights. The conditional spin
    # correlator is ratio of ensemble-averaged numerator to occupancy probability.
    particle_survival=particle_number/float(N)
    particle_mean,particle_sem=mean_sem(particle_survival)
    particle_number_mean,particle_number_sem=mean_sem(particle_number)
    single_mean,single_sem=mean_sem(single_occ)
    corr_mean,corr_sem=mean_sem(spin_corr)
    cond_mean,cond_sem=mean_sem(conditioning_prob)
    s2_mean,s2_sem=mean_sem(s2_total)
    conditioned_corr=np.divide(
        corr_mean,cond_mean,out=np.full_like(corr_mean,np.nan),where=cond_mean>1e-14
    )
    # Delta-method SEM for the ratio of ensemble-averaged spin numerator
    # and conditioning probability (the relevant conditional ensemble).
    influence=(spin_corr-conditioned_corr[None,:,:,:]*conditioning_prob)
    conditioned_corr_sem=np.divide(
        np.std(influence,axis=0,ddof=1)/np.sqrt(ntraj) if ntraj>1 else np.zeros_like(corr_mean),
        cond_mean,out=np.full_like(corr_mean,np.nan),where=cond_mean>1e-14
    )

    outdir=dataset_dir/f'analysis_{initial}_N{N}'
    outdir.mkdir(exist_ok=True)
    np.savez_compressed(
        outdir/f'{prefix}_analysis_data.npz',
        times=times,particle_number_per_trajectory=particle_number,
        particle_survival_per_trajectory=particle_survival,
        single_occupancy_probability_per_trajectory=single_occ,
        spin_correlation_per_trajectory=spin_corr,
        conditioning_probability_per_trajectory=conditioning_prob,
        S2_total_per_trajectory=s2_total,
        loss_events_cumulative=loss_events,loss_events_per_step=loss_events_step,
        jump_event_times=jump_event_times,jump_event_sites=jump_event_sites,
        particle_number_mean=particle_number_mean,particle_number_sem=particle_number_sem,
        particle_survival_mean=particle_mean,particle_survival_sem=particle_sem,
        single_occupancy_probability_mean=single_mean,single_occupancy_probability_sem=single_sem,
        spin_correlation_mean=corr_mean,spin_correlation_sem=corr_sem,
        conditioning_probability_mean=cond_mean,conditioning_probability_sem=cond_sem,
        conditioned_spin_correlation=conditioned_corr,
        conditioned_spin_correlation_sem=conditioned_corr_sem,
        S2_total_mean=s2_mean,S2_total_sem=s2_sem,
        selected_pairs=np.asarray(selected_pairs,dtype=np.int16),
        metadata_json=np.asarray(json.dumps(metadata)),
    )

    # 1) Unconditioned and occupancy-conditioned spin correlations.
    plot_pair_timeseries(times,corr_mean,corr_sem,selected_pairs,outdir,prefix,
                         'Spin correlations','<S_i . S_j>')
    plot_pair_timeseries(times,conditioned_corr,conditioned_corr_sem,selected_pairs,outdir,prefix,
                         'Conditioned spin correlations','<S_i . S_j> conditioned on both sites singly occupied')

    # 2) Particle survival and S_total^2.
    fig,ax=plt.subplots(figsize=(8.5,5.4))
    ax.plot(times,particle_mean,lw=2,label='Ensemble mean')
    ax.fill_between(times,particle_mean-particle_sem,particle_mean+particle_sem,alpha=.2)
    ax.set(xlabel='Time',ylabel='Remaining particle fraction',title='Particle survival')
    ax.set_ylim(bottom=0); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); save_plot(fig,outdir/f'{prefix}_particle_survival')

    fig,ax=plt.subplots(figsize=(8.5,5.4))
    ax.plot(times,s2_mean,lw=2,label=r'$\langle S_{\mathrm{tot}}^2\rangle$')
    ax.fill_between(times,s2_mean-s2_sem,s2_mean+s2_sem,alpha=.2)
    ax.set(xlabel='Time',ylabel=r'$\langle \mathbf{S}_{\rm tot}^2\rangle$',title=r'Total spin squared')
    ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); save_plot(fig,outdir/f'{prefix}_S2_total')

    # 3) Conditioning probabilities: selected pair time traces plus final matrix.
    plot_pair_timeseries(times,cond_mean,cond_sem,selected_pairs,outdir,prefix,
                         'Conditioning probabilities','P(both sites singly occupied)')
    plot_matrix(cond_mean[-1],outdir/f'{prefix}_conditioning_probability_matrix_final',
                'Pair single-occupancy probability at final time',r'$P(\Pi_i^{(1)}=1,\Pi_j^{(1)}=1)$')
    plot_matrix(corr_mean[-1],outdir/f'{prefix}_spin_correlation_matrix_final',
                'Spin-correlation matrix at final time',r'$\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle$')

    # 4) Loss-event statistics, including the distribution P(number of jumps=m,t).
    max_events=N//2
    event_distribution=np.zeros((max_events+1,ntime),float)
    for m in range(max_events+1):
        event_distribution[m]=np.mean(loss_events==m,axis=0)
    fig,ax=plt.subplots(figsize=(9,5.8))
    image=ax.imshow(event_distribution,origin='lower',aspect='auto',interpolation='nearest',
                    extent=[times[0],times[-1],-0.5,max_events+0.5],cmap='viridis',vmin=0,vmax=max(1e-15,event_distribution.max()))
    ax.set(xlabel='Time',ylabel='Cumulative number of pair-loss events',
           title='Trajectory distribution of pair-loss events')
    ax.set_yticks(range(max_events+1)); fig.colorbar(image,ax=ax,label='Probability')
    fig.tight_layout(); save_plot(fig,outdir/f'{prefix}_loss_event_distribution')

    fig,ax=plt.subplots(figsize=(8.5,5.4))
    bins=np.arange(-0.5,max_events+1.5,1)
    ax.hist(loss_events[:,-1],bins=bins,density=True,rwidth=.85)
    ax.set(xlabel='Total pair-loss events in a trajectory',ylabel='Fraction of trajectories',
           title='Final loss-event count distribution')
    ax.set_xticks(range(max_events+1)); ax.grid(axis='y',alpha=.25)
    fig.tight_layout(); save_plot(fig,outdir/f'{prefix}_final_loss_event_histogram')

    fig,ax=plt.subplots(figsize=(9,5.5))
    for tr in range(min(ntraj,20)):
        ax.step(times,loss_events[tr],where='post',lw=1,label=f'Traj. {tr}' if tr<8 else None)
    ax.set(xlabel='Time',ylabel='Cumulative loss events',title='Loss events in individual trajectories')
    ax.grid(alpha=.25)
    if ntraj: ax.legend(fontsize=8,ncol=2)
    fig.tight_layout(); save_plot(fig,outdir/f'{prefix}_individual_trajectory_loss_events')

    # Consistency check: each pair-loss event should remove two particles.
    expected_particles=N-2*loss_events
    max_number_event_mismatch=float(np.max(np.abs(particle_number-expected_particles)))
    report={
        'dataset_directory':str(dataset_dir.resolve()),'analysis_directory':str(outdir.resolve()),
        'N':N,'N_traj':ntraj,'initial_condition':initial,
        'pairs_plotted':[list(pair) for pair in selected_pairs],
        'max_abs_particle_number_minus_(N-2*events)':max_number_event_mismatch,
        'note_conditioning':'P_ij=<Pi_i^(1) Pi_j^(1)>; conditional correlator is ensemble mean <Si.Sj> divided by ensemble mean P_ij.',
        'note_S2':'S_total^2=sum_i <S_i^2> + 2 sum_{i<j}<S_i.S_j>; S_i^2=(3/4)Pi_i^(1).',
    }
    with (outdir/f'{prefix}_analysis_report.json').open('w',encoding='utf-8') as f:
        json.dump(report,f,indent=2)
    print(f'Max particle-number / event-count consistency deviation: {max_number_event_mismatch:.3e}')
    print(f'Analysis arrays and plots saved in:\n{outdir.resolve()}')
    return outdir


if __name__=='__main__':
    # Set this to a dataset folder to analyse a particular run. None selects
    # the most recently modified pairloss_* dataset under pair_loss_datasets/.
    DATASET_DIR=None
    # Example: PAIRS_TO_PLOT=[(0,1),(0,7),(3,4)]; use 'all' for every i<j pair.
    PAIRS_TO_PLOT=None  # None selects three representative pairs; or set e.g. [(0,1),(0,7),(3,4)].
    main(dataset_dir=DATASET_DIR,pairs=PAIRS_TO_PLOT)
