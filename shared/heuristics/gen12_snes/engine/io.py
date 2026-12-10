"""MNIST checkpoint/selection adapters; no dependence on historical packages."""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from .selection import normalize_selection

TORCH_SHAPES = {'0.weight': (100,784), '0.bias': (100,),
                '2.weight': (100,100), '2.bias': (100,),
                '4.weight': (10,100), '4.bias': (10,)}
KEY_MAP = dict(zip(TORCH_SHAPES, ('W1','b1','W2','b2','W3','b3')))
CANONICAL_SHAPES = {KEY_MAP[k]: s[::-1] if len(s)==2 else s for k,s in TORCH_SHAPES.items()}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_checkpoint(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    state = payload.get('state_dict', payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict) or set(state) != set(TORCH_SHAPES):
        raise ValueError('Expected six-tensor 784-100-ReLU-100-ReLU-10 MNIST checkpoint')
    if 'state_dict' in payload:
        if payload.get('output_activation','linear') != 'linear':
            raise ValueError('Linear output logits required')
        if payload.get('layer_widths',[784,100,100,10]) != [784,100,100,10]:
            raise ValueError('Incorrect checkpoint architecture')
    model = torch.nn.Sequential(torch.nn.Linear(784,100), torch.nn.ReLU(),
                                torch.nn.Linear(100,100), torch.nn.ReLU(), torch.nn.Linear(100,10))
    for name,shape in TORCH_SHAPES.items():
        t=state[name]
        if not isinstance(t,torch.Tensor) or t.dtype!=torch.float32 or tuple(t.shape)!=shape or not torch.isfinite(t).all():
            raise ValueError(f'Invalid tensor: {name}')
    model.load_state_dict(state)
    arrays={KEY_MAP[k]:np.array(v.numpy().T if v.ndim==2 else v.numpy(),dtype=np.float32,order='C',copy=True) for k,v in state.items()}
    return arrays,model,payload

def load_selection(path, model):
    def unique(pairs):
        result={}
        for k,v in pairs:
            if k in result: raise ValueError(f'Duplicate JSON key: {k}')
            result[k]=v
        return result
    selection=normalize_selection(model,json.loads(Path(path).read_text(),object_pairs_hook=unique))
    masks={k:np.zeros(s,dtype=bool) for k,s in TORCH_SHAPES.items()}
    for t in selection['targets']:
        m=masks[t['parameter']].reshape(-1)
        if t.get('all'): m[:]=True
        else: m[t['indices']]=True
    return {KEY_MAP[k]:np.array(v.T if v.ndim==2 else v,order='C',copy=True) for k,v in masks.items()},selection

def save_checkpoint(arrays, template, path):
    state={k:torch.from_numpy(np.array(arrays[n].T if len(TORCH_SHAPES[k])==2 else arrays[n],order='C',copy=True)) for k,n in KEY_MAP.items()}
    payload={**template,'state_dict':state} if 'state_dict' in template else state
    with Path(path).open('xb') as f: torch.save(payload,f)

class RawCoordinates:
    """One raw delta per JSON-selected scalar, including arbitrary sparse masks."""
    def __init__(self,x,y,reference,masks):
        from .model import forward
        self.x,self.y=x,y
        self.base={k:v.copy() for k,v in reference.items()}
        self.masks=masks
        self.dimension=sum(int(m.sum()) for m in masks.values())
        if self.dimension<1: raise ValueError('Selection is empty')
        self.logits0=forward(reference,x)[-1]
        self.metadata={'dimension':self.dimension,'geometry':'raw','full_parameter_map_rank':self.dimension}
    def materialize(self,theta):
        theta=np.asarray(theta,dtype=np.float32)
        if theta.shape!=(self.dimension,) or not np.isfinite(theta).all(): raise ValueError('Invalid coordinate vector')
        result={k:v.copy() for k,v in self.base.items()}
        offset=0
        for k,m in self.masks.items():
            size=int(m.sum())
            # Zero must preserve original float bits, including negative zero.
            delta=theta[offset:offset+size]; ids=np.flatnonzero(m.ravel())
            active=delta!=0
            result[k].ravel()[ids[active]]+=delta[active]
            offset+=size
        return result
    def logits(self,theta,indices=None):
        from .model import forward
        return forward(self.materialize(theta),self.x if indices is None else self.x[indices])[-1]
    def evaluate(self,theta,indices=None):
        from .model import score
        return score(self.logits(theta,indices),self.y if indices is None else self.y[indices])
