"""Run extracted Gen12 SNES from a checkpoint and JSON parameter selection."""
import os
# Match the original Gen12 numerical runtime before importing NumPy.
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import sys
import time
import hashlib
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
    __package__='shared.heuristics.gen12_snes.engine'
import numpy as np
from .io import load_checkpoint,load_selection,save_checkpoint,digest,RawCoordinates
from .model import forward,score,metrics
from .coordinates import GlobalCoordinates
from .audit import audit_model_changes
from .snes import PersistentSNES
from ..provenance import restore_optimizer


def load_data(path):
    """Explicit data only: normalized x/y or original Gen12 raw MNIST archive."""
    with np.load(path,allow_pickle=False) as data:
        if {'x','y'} <= set(data.files):
            x=np.array(data['x'],dtype=np.float32).reshape(-1,784)
            y=np.array(data['y'])
            description={'format':'x/y','normalization':'already normalized; no rescaling','count':len(y)}
        elif {'x_train','y_train'} <= set(data.files):
            ids=np.random.default_rng(2026).permutation(60000)[35000:45000]
            if len(data['x_train'])!=60000 or len(data['y_train'])!=60000:
                raise ValueError('Original Gen12 archive must contain 60000 training samples')
            x=data['x_train'][ids].reshape(-1,784).astype(np.float32)/255
            y=data['y_train'][ids]
            description={'format':'Gen12 x_train/y_train','split_seed':2026,'repair_slice':[35000,45000],'normalization':'divide by 255','count':len(y)}
        else: raise ValueError('NPZ must contain x/y (normalized) or x_train/y_train (raw Gen12 MNIST)')
    if y.shape!=(len(x),) or len(y)==0 or not np.issubdtype(y.dtype,np.integer) or not np.isin(y,np.arange(10)).all():
        raise ValueError('Invalid integer labels; expected shape (N,) and values 0..9')
    if not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('Inputs must be finite normalized pixels in [0,1]')
    return x,y.astype(np.int64),description


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True,help='Fitness NPZ: normalized x/y, or original Gen12 x_train/y_train')
    p.add_argument('--output',type=Path,required=True,help='New directory; existing results are never overwritten')
    p.add_argument('--config',type=Path,help='Partial overrides of config.json')
    p.add_argument('--budget',type=int,required=True,help='SNES objective-call cap, excluding initial baseline/geometry and final audit; complete generations only')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--resume-state',type=Path)
    p.add_argument('--check-only',action='store_true',help='Load/validate inputs and origin; do not run SNES or create output')
    a=p.parse_args(argv)
    config=json.loads(Path(__file__).with_name('config.json').read_text())
    if a.config:
        extra=json.loads(a.config.read_text())
        if not isinstance(extra,dict): p.error('Config must be a JSON object')
        unknown=set(extra)-set(config)-{'eta_sigma','batch_size'}
        if unknown: p.error(f'Unknown config keys: {sorted(unknown)}')
        config.update(extra)
    for key in ('population','batch_size'):
        if key in config and type(config[key]) is not int: p.error(f'{key} must be an integer')
    previous=-1
    for phase in config['phases']:
        threshold=phase['from_evaluation']; factor=phase['sigma_multiplier']
        if type(threshold) is not int or threshold<0 or threshold<=previous or not np.isfinite(factor) or factor<=0:
            p.error('Phases require increasing nonnegative integer thresholds and positive finite multipliers')
        previous=threshold
    if a.seed<0: p.error('Seed must be nonnegative')
    if a.output.exists(): p.error('Output directory already exists')
    started=time.perf_counter()
    reference,torch_model,template=load_checkpoint(a.checkpoint)
    masks,selection=load_selection(a.selection,torch_model)
    x,y,data_meta=load_data(a.data)
    config.setdefault('batch_size',len(y))
    if config['geometry']=='raw':
        coordinates=RawCoordinates(x,y,reference,masks)
    else:
        coordinates=GlobalCoordinates(x,y,reference,masks,config)
    initial_loss=score(coordinates.logits0,y)
    context={'checkpoint_sha256':digest(a.checkpoint),'selection_sha256':digest(a.selection),
             'data_sha256':digest(a.data),'seed':a.seed,'dimension':coordinates.dimension,
             'source_sha256':{f.name:digest(f) for f in Path(__file__).parent.glob('*.py')}}
    optimizer=(restore_optimizer(a.resume_state,context,config) if a.resume_state else
               PersistentSNES(coordinates.dimension,len(y),a.seed,config,initial_loss))
    if a.budget<optimizer.calls+optimizer.generation_cost: p.error('Budget must permit at least one complete new generation')
    audit_model_changes(reference,coordinates.materialize(np.zeros(coordinates.dimension)),masks)
    origin=coordinates.materialize(np.zeros(coordinates.dimension))
    if any(not np.array_equal(origin[k].view(np.uint32),reference[k].view(np.uint32)) for k in reference):
        raise RuntimeError('Zero coordinates changed checkpoint')
    if a.resume_state and abs(coordinates.evaluate(optimizer.best_theta)-optimizer.best_loss)>2e-5:
        raise RuntimeError('Resumed best archive does not reproduce CE')
    plan={'algorithm':'Gen12 persistent SNES','config':config,'context':context,'data':data_meta,
          'coordinates':coordinates.metadata,'budget_cap':a.budget,'generation_cost':optimizer.generation_cost,
          'planned_final_calls':a.budget//optimizer.generation_cost*optimizer.generation_cost,
          'prefix_calls':optimizer.calls,'initial_ce':initial_loss,'objective':'minimize cross_entropy',
          'checkpoint':str(a.checkpoint.resolve()),'selection':str(a.selection.resolve()),
          'resume_state':str(a.resume_state.resolve()) if a.resume_state else None,
          'resume_state_sha256':digest(a.resume_state) if a.resume_state else None,
          'extra_calls':'baseline/geometry initialization and final full-forward audit are outside the SNES budget'}
    print(json.dumps({k:plan[k] for k in ['algorithm','budget_cap','generation_cost','planned_final_calls','initial_ce']},indent=2),flush=True)
    print('Search dimension:',coordinates.dimension,flush=True)
    if a.check_only:
        print('Input check passed; no optimization performed.',flush=True)
        return
    a.output.mkdir(parents=True,exist_ok=False)
    write=lambda name,obj:(a.output/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    write('plan.json',plan); write('selection.json',selection)
    write('status.json',{'status':'running'})
    try:
        with (a.output/'progress.jsonl').open('x') as log:
            while optimizer.calls+optimizer.generation_cost<=a.budget:
                record=optimizer.step(coordinates)
                log.write(json.dumps(record,allow_nan=False)+'\n'); log.flush()
                print(f"Generation {optimizer.generation}; calls {optimizer.calls}/{a.budget}; best CE {optimizer.best_loss:.8f}",flush=True)
        best=coordinates.materialize(optimizer.best_theta)
        audit=audit_model_changes(reference,best,masks)
        logits=forward(best,x)[-1]
        error=float(np.max(np.abs(logits-coordinates.logits(optimizer.best_theta))))
        if error>2e-4 or abs(score(logits,y)-optimizer.best_loss)>2e-5:
            raise RuntimeError('Cached/full forward archive mismatch')
        save_checkpoint(best,template,a.output/'model.pt')
        np.savez_compressed(a.output/'weights.npz',**best)
        optimizer.save(a.output/'state.npz',context)
        report={'plan':plan,'ledger':optimizer.ledger(),'baseline':metrics(reference,x,y),
                'fitness':metrics(best,x,y,reference),'permission_audit':audit,
                'cached_full_max_error':error,'seconds':time.perf_counter()-started,
                'model_sha256':digest(a.output/'model.pt'),'test_set_evaluated':False}
        write('report.json',report);write('status.json',{'status':'completed'})
        print('Saved:',a.output/'model.pt',flush=True)
    except BaseException as e:
        write('status.json',{'status':'failed','error':f'{type(e).__name__}: {e}'})
        raise

if __name__=='__main__': main()
