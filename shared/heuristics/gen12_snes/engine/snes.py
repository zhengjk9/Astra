"""Persistent, full-dimensional SNES; no neuron selection or task derivative.

One generation is atomic. Full mode evaluates lambda samples and the new mean
on all repair examples. Optional shared-batch mode additionally confirms the
batch champion on the full repair set; its best archive only compares full CE.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .utilities import _rank_utilities


class PersistentSNES:
    def __init__(self,dimension,example_count,seed,config,initial_loss):
        self.dimension=int(dimension)
        self.example_count=int(example_count)
        self.config=dict(config)
        self.population=int(config.get('population',64))
        self.batch_size=int(config.get('batch_size',example_count))
        if self.population<4 or self.population%2 or not 1<=self.batch_size<=example_count:
            raise ValueError('An even population >=4 and a valid batch size are required')
        self.eta_mu=float(config.get('eta_mu',1.))
        self.eta_sigma=float(config.get('eta_sigma',(3+np.log(dimension))/(5*np.sqrt(dimension))))
        self.minimum=float(config.get('sigma_min',1e-5))
        self.maximum=float(config.get('sigma_max',2.))
        initial_sigma=np.broadcast_to(np.asarray(config.get('sigma',.06),dtype=np.float64),(dimension,)).copy()
        if (not np.isfinite([self.eta_mu,self.eta_sigma,self.minimum,self.maximum]).all()
                or self.eta_mu<=0 or self.eta_sigma<=0 or not 0<self.minimum<=self.maximum
                or not np.isfinite(initial_sigma).all() or np.any(initial_sigma<self.minimum)
                or np.any(initial_sigma>self.maximum) or not np.isfinite(initial_loss)):
            raise ValueError('Invalid SNES scale/rate/initial loss')
        self.mu=np.zeros(dimension,dtype=np.float64)
        self.std=initial_sigma
        self.best_theta=np.zeros(dimension,dtype=np.float64)
        self.best_loss=float(initial_loss)
        self.best_source='original_checkpoint'
        self.best_call=0
        self.rng=np.random.default_rng(seed)
        self.batch_rng=np.random.default_rng(np.random.SeedSequence([int(seed),12012]))
        self.generation=0
        self.calls=0
        self.sampled_proposals=0
        self.mean_evaluations=0
        self.champion_confirmations=0
        self.full_evaluations=0
        self.subset_evaluations=0
        self.examples_evaluated=0
        self.invalid_evaluations=0
        self.phase_multiplier=1.

    @property
    def minibatch(self):return self.batch_size<self.example_count

    @property
    def generation_cost(self):return self.population+1+int(self.minibatch)

    def _phase(self):
        multiplier=1.
        for phase in self.config.get('phases',[]):
            if self.calls>=int(phase['from_evaluation']):
                multiplier=float(phase['sigma_multiplier'])
        applied=None
        if multiplier!=self.phase_multiplier:
            if not np.isfinite(multiplier) or multiplier<=0:raise ValueError('Invalid phase multiplier')
            old=self.phase_multiplier
            self.std=np.clip(self.std*(multiplier/old),self.minimum,self.maximum)
            self.phase_multiplier=multiplier
            applied=dict(at_completed_calls=self.calls,previous_multiplier=old,multiplier=multiplier)
        return applied

    def _evaluate(self,coordinates,theta,indices,source):
        value=float(coordinates.evaluate(theta,indices))
        self.calls+=1
        is_full=indices is None
        n=self.example_count if is_full else len(indices)
        self.examples_evaluated+=n
        self.full_evaluations+=int(is_full)
        self.subset_evaluations+=int(not is_full)
        if source=='sample':self.sampled_proposals+=1
        elif source=='mean':self.mean_evaluations+=1
        elif source=='champion_confirmation':self.champion_confirmations+=1
        else:raise ValueError('Unknown evaluation source')
        if not np.isfinite(value):
            self.invalid_evaluations+=1
            value=float('inf')
        if is_full and value<self.best_loss:
            self.best_loss=value
            self.best_theta=np.array(theta,dtype=np.float64,copy=True)
            self.best_source=source
            self.best_call=self.calls
        return value

    def step(self,coordinates):
        if coordinates.dimension!=self.dimension or len(coordinates.y)!=self.example_count:
            raise ValueError('Fixed coordinate map/dataset differs from optimizer state')
        before_calls=self.calls
        previous_best=self.best_loss
        phase=self._phase()
        indices=(np.sort(self.batch_rng.choice(self.example_count,self.batch_size,replace=False))
                 if self.minibatch else None)
        half=self.rng.standard_normal((self.population//2,self.dimension))
        noise=np.concatenate((half,-half),axis=0)
        points=self.mu+self.std*noise
        losses=np.array([self._evaluate(coordinates,point,indices,'sample') for point in points])
        utilities=_rank_utilities(losses)
        mean_step=self.eta_mu*self.std*(utilities@noise)
        self.mu+=mean_step
        self.std*=np.exp(.5*self.eta_sigma*(utilities@(noise*noise-1.)))
        self.std=np.clip(self.std,self.minimum,self.maximum)
        if not np.isfinite(self.mu).all() or not np.isfinite(self.std).all() or np.any(self.std<=0):
            raise RuntimeError('Search distribution became invalid')
        mean_loss=self._evaluate(coordinates,self.mu,None,'mean')
        champion_loss=None
        if self.minibatch:
            champion_loss=self._evaluate(coordinates,points[int(np.argmin(losses))],None,'champion_confirmation')
        self.generation+=1
        if self.calls-before_calls!=self.generation_cost:raise RuntimeError('Generation call ledger mismatch')
        return dict(generation=self.generation,evaluations=self.calls,
                    sampled_proposals=self.sampled_proposals,mean_evaluations=self.mean_evaluations,
                    champion_confirmations=self.champion_confirmations,
                    full_evaluations=self.full_evaluations,subset_evaluations=self.subset_evaluations,
                    examples_evaluated=self.examples_evaluated,
                    full_repair_equivalent_evaluations=self.examples_evaluated/self.example_count,
                    rank_batch_size=self.batch_size,mean_loss_full=mean_loss,
                    batch_champion_loss_full=champion_loss,population_best_rank_loss=float(losses.min()),
                    best_loss_full=self.best_loss,best_improvement=previous_best-self.best_loss,
                    best_call=self.best_call,best_source=self.best_source,
                    sigma_mean=float(self.std.mean()),sigma_min=float(self.std.min()),
                    sigma_max=float(self.std.max()),sigma_median=float(np.median(self.std)),
                    mu_norm=float(np.linalg.norm(self.mu)),mean_step_norm=float(np.linalg.norm(mean_step)),
                    phase_change=phase,phase_multiplier=self.phase_multiplier,
                    invalid_evaluations=self.invalid_evaluations,all_coordinate_variances_positive=True)

    def ledger(self):
        return {key:getattr(self,key) for key in ('dimension','example_count','population','batch_size','eta_mu',
            'eta_sigma','minimum','maximum','generation','calls','sampled_proposals','mean_evaluations',
            'champion_confirmations','full_evaluations','subset_evaluations','examples_evaluated',
            'invalid_evaluations','phase_multiplier','best_loss','best_source','best_call')}

    def save(self,path,context):
        meta=dict(ledger=self.ledger(),config=self.config,rng=self.rng.bit_generator.state,
                  batch_rng=self.batch_rng.bit_generator.state,context=context,
                  state_boundary='complete_generation',best_archive_is_separate_from_mu=True)
        path=Path(path)
        with path.open('xb') as handle:
            np.savez_compressed(handle,mu=self.mu,std=self.std,best_theta=self.best_theta,
                                metadata_json=np.array(json.dumps(meta)))

    @classmethod
    def restore(cls,path,context,config):
        with np.load(path,allow_pickle=False) as archive:
            if set(archive.files)!={'mu','std','best_theta','metadata_json'}:raise ValueError('Unexpected state keys')
            meta=json.loads(str(archive['metadata_json']))
            arrays={name:archive[name].copy() for name in ('mu','std','best_theta')}
        if meta['context']!=context or meta['config']!=config or meta['state_boundary']!='complete_generation':
            raise ValueError('State provenance/config/boundary mismatch')
        ledger=meta['ledger']
        instance=cls(ledger['dimension'],ledger['example_count'],0,config,ledger['best_loss'])
        if set(ledger)!=set(instance.ledger()):raise ValueError('Unexpected saved ledger keys')
        for name in ('population','batch_size','eta_mu','eta_sigma','minimum','maximum'):
            if ledger[name]!=getattr(instance,name):raise ValueError('Saved ledger disagrees with configuration')
        for name in ('generation','calls','sampled_proposals','mean_evaluations','champion_confirmations',
                     'full_evaluations','subset_evaluations','examples_evaluated','invalid_evaluations','best_call'):
            if not isinstance(ledger[name],int) or ledger[name]<0:raise ValueError('Invalid saved counter')
        if not 0<=ledger['best_call']<=ledger['calls']:raise ValueError('Invalid archive call')
        if not np.isfinite(ledger['phase_multiplier']) or ledger['phase_multiplier']<=0:
            raise ValueError('Invalid phase multiplier')
        for name,value in ledger.items():setattr(instance,name,value)
        for name,array in arrays.items():
            if array.shape!=(instance.dimension,) or array.dtype!=np.float64 or not np.isfinite(array).all():
                raise ValueError('Invalid saved distribution array')
            setattr(instance,name,array)
        if (np.any(instance.std<instance.minimum) or np.any(instance.std>instance.maximum)
                or instance.calls!=instance.generation*instance.generation_cost):
            raise ValueError('State is not a valid complete generation')
        if (instance.calls!=instance.sampled_proposals+instance.mean_evaluations+instance.champion_confirmations
                or instance.calls!=instance.full_evaluations+instance.subset_evaluations
                or instance.examples_evaluated!=instance.full_evaluations*instance.example_count+instance.subset_evaluations*instance.batch_size):
            raise ValueError('Saved evaluation counters are inconsistent')
        instance.rng.bit_generator.state=meta['rng']
        instance.batch_rng.bit_generator.state=meta['batch_rng']
        return instance
