"""Double precision ETL on GPU; frozen dyngen semantics, independent Philox RNG.

No production publication is performed here. Negative-state clipping is native
and recorded; invalid propensities/counts are fatal. Never use fast-math.
"""
from pathlib import Path
import json
import time

import numpy as np


def load_model(folder):
    folder = Path(folder)
    meta = json.loads((folder/'model.json').read_text())
    data = {name: np.fromfile(folder/desc['file'],dtype=desc['dtype']).reshape(desc['shape'])
            for name,desc in meta['arrays'].items()}
    genes = len(meta['genes'])
    if not 0 < genes <= 1024 or data['initial'].shape != (64,3*genes):
        raise ValueError('Unsupported frozen molecular state dimensions')
    if not np.isfinite(data['parameters']).all() or not np.isfinite(data['edge']).all():
        raise ValueError('Invalid reaction parameters')
    if not np.array_equal(np.sort(data['molecules'].ravel()),np.arange(3*genes)):
        raise ValueError('Molecular indices are not a partition')
    return meta,data


def step_counts(states, counts, molecules, update_mask=None):
    """CPU deterministic oracle for simultaneous stoichiometry + native clipping."""
    x = np.array(states, dtype=np.float64, copy=True)
    n = np.asarray(counts,dtype=np.float64)
    x[:,molecules[:,0]] += n[:,:,0]-n[:,:,1]-n[:,:,3]
    x[:,molecules[:,1]] += n[:,:,1]-n[:,:,4]
    x[:,molecules[:,2]] += n[:,:,2]-n[:,:,5]
    if update_mask is not None:
        x = np.where(np.asarray(update_mask,dtype=bool),x,states)
    return np.maximum(x,0)


class ETL:
    def __init__(self,meta,data,include_paths=()):
        import cupy as cp
        self.cp,self.meta,self.data = cp,meta,data
        self.genes=len(meta['genes'])
        options=('--std=c++11','--fmad=false')+tuple('-I'+str(p) for p in include_paths)
        self.module=cp.RawModule(code=Path(__file__).with_suffix('.cu').read_text(),options=options)
        self.arrays=tuple(cp.asarray(data[key]) for key in
            ('molecules','parameters','ptr','regulators','positive','edge'))
        size=cp.zeros(1,dtype=cp.int32)
        self.module.get_function('rng_size')((1,),(1,),(size,))
        self.rng_size=int(size.get()[0])

    def rates(self,states,targets,multipliers=None):
        cp=self.cp
        x=cp.asarray(states,dtype=cp.float64)
        t=cp.asarray(targets,dtype=cp.int32)
        m=cp.zeros(len(x),dtype=cp.float64) if multipliers is None else cp.asarray(multipliers,dtype=cp.float64)
        out=cp.empty((len(x),self.genes,6),dtype=cp.float64)
        self.module.get_function('probe_rates')(((len(x)*self.genes+255)//256,),(256,),
            (x,np.int32(len(x)),np.int32(self.genes),t,m,*self.arrays,out))
        return out.get()

    def simulate(self,states,targets,times,*,seed=0,ids=None,deadline=None,progress=None,update_mask=None,multipliers=None):
        cp=self.cp
        times=np.asarray(times,dtype=np.float64)
        tau=float(self.meta['tau'])
        steps=np.rint(np.diff(times)/tau).astype(np.int64)
        if (times[0]!=0 or np.any(steps<=0) or
                not np.allclose(steps*tau,np.diff(times),rtol=0,atol=1e-9)):
            raise ValueError('Invalid physical ETL clock')
        source=np.asarray(states,dtype=np.float64)
        if (source.ndim!=2 or source.shape[1]!=3*self.genes or
            not np.isfinite(source).all() or np.any(source<0) or np.any(source!=np.rint(source))):
            raise ValueError('Invalid complete molecular initial states')
        targets=np.asarray(targets,dtype=np.int32)
        if targets.shape!=(len(source),) or np.any(targets < -1) or np.any(targets>=self.genes):
            raise ValueError('Unknown transcription target')
        ids=np.arange(len(source),dtype=np.uint64) if ids is None else np.asarray(ids,dtype=np.uint64)
        if ids.shape!=(len(source),) or len(np.unique(ids))!=len(ids) or np.any(ids>2**53):
            raise ValueError('Unique bounded trajectory identities required')
        x,t=cp.asarray(source),cp.asarray(targets)
        # Target transcription multiplier per trajectory; 0 (default) is the native KO.
        mult=np.zeros(len(source)) if multipliers is None else np.asarray(multipliers,dtype=np.float64)
        if mult.shape!=(len(source),) or not np.isfinite(mult).all() or np.any(mult<0):
            raise ValueError('Invalid target transcription multipliers')
        m=cp.asarray(mult)
        mask=np.ones(3*self.genes,dtype=np.int32) if update_mask is None else np.asarray(update_mask)
        if mask.shape!=(3*self.genes,) or not np.isin(mask,[0,1]).all():
            raise ValueError('Burn mask must select complete molecular rows')
        mask=cp.asarray(mask,dtype=cp.int32)
        raw=cp.empty(len(x)*self.genes*self.rng_size,dtype=cp.uint8)
        flags=cp.zeros(len(x),dtype=cp.int32)
        self.module.get_function('init_rng')(((len(x)*self.genes+255)//256,),(256,),
            (raw,cp.asarray(ids),np.int32(self.genes),np.int32(len(x)),np.uint64(seed)))
        result=[source.copy()]; segment_flags=[]
        kernel=self.module.get_function('advance')
        for segment,total in enumerate(steps):
            flags.fill(0)
            remaining=int(total)
            while remaining:
                if deadline is not None and time.monotonic()>=deadline:
                    raise TimeoutError('GPU ETL budget reached')
                chunk=min(remaining,1024)
                kernel((len(x),),(256,),(x,raw,np.int32(self.genes),t,m,*self.arrays,
                    np.int32(chunk),np.float64(tau),flags,mask),shared_mem=3*self.genes*8)
                cp.cuda.get_current_stream().synchronize()
                remaining-=chunk
                if np.any(flags.get() & 6):
                    raise FloatingPointError('Invalid native propensity/count; output quarantined')
            result.append(x.get()); segment_flags.append(flags.get())
            if progress:
                progress(segment,float(times[segment+1]))
        return np.stack(result),np.stack(segment_flags)


def distribution_comparison(prediction,reference,molecules):
    """Descriptive independent-ensemble discrepancy, not an automatic PASS."""
    p=np.asarray(prediction)[:,:,molecules[:,1]]
    r=np.asarray(reference)[:,:,molecules[:,1]]
    rmse=np.sqrt(np.mean((p.mean(1)-r.mean(1))**2))
    return dict(rna_mean_relative_rmse=float(rmse/(np.sqrt(np.mean(r.mean(1)**2))+1e-12)),
        rna_marginal_w1_normalized=float(np.mean(np.abs(np.sort(p,axis=1)-np.sort(r,axis=1)))/
                                       (np.mean(r)+1e-12)),
        total_variance_ratio=float(np.var(p,axis=1).sum()/(np.var(r,axis=1).sum()+1e-12)))
