"""Full-dimensional, permission-preserving coordinates for global SNES.

All permitted scalars remain searchable in every proposal.  There is no
neuron ranking, localization, sparse shortlist, class direction, or fitted
parameter.  The optional full-rank geometry is computed ONCE from the original
repair activations and remains fixed for the lifetime of a persistent SNES
distribution.  Labels are used only by the forward-only CE objective.
"""
from __future__ import annotations

import numpy as np
from .model import SHAPES, forward, score


def _validate_permissions(reference, masks):
    if set(reference) != set(SHAPES) or set(masks) != set(SHAPES):
        raise ValueError('Expected exactly six model arrays and permission masks')
    for name, shape in SHAPES.items():
        value, mask = reference[name], masks[name]
        if (not isinstance(value, np.ndarray) or value.shape != shape
                or value.dtype != np.dtype(np.float32) or not np.isfinite(value).all()):
            raise ValueError(f'{name}: invalid model array')
        if (not isinstance(mask, np.ndarray) or mask.shape != shape
                or mask.dtype != np.dtype(bool)):
            raise ValueError(f'{name}: invalid permission mask')
    if masks['W1'].any() or masks['b3'].any():
        raise ValueError('This global cache requires the uploaded immutable W1 and b3')
    pools = []
    for weight, bias in (('W2', 'b1'), ('W3', 'b2')):
        any_row, full_row = masks[weight].any(1), masks[weight].all(1)
        if not np.array_equal(any_row, full_row):
            raise ValueError(f'{weight}: partial outgoing-row permissions are unsupported')
        if not np.array_equal(full_row, masks[bias]):
            raise ValueError(f'{weight} source permissions do not match {bias}')
        pools.append(np.flatnonzero(full_row).astype(np.int64))
    if not all(len(pool) for pool in pools):
        raise ValueError('whiten/rms coordinates require nonempty source pools in both layers')
    return pools


def _rms(values, axis=None):
    return np.sqrt(np.mean(np.square(values, dtype=np.float64), axis=axis))


def _feature_transform(features, geometry, activation_floor, ridge_fraction):
    """Invertible source-space map; all eigenmodes survive regularization."""
    count = features.shape[1]
    moment = features.astype(np.float64).T @ features.astype(np.float64) / len(features)
    ridge = max(ridge_fraction * float(np.trace(moment)) / count, activation_floor**2)
    if geometry == 'identity':
        transform = np.eye(count, dtype=np.float64)
    elif geometry == 'rms':
        transform = np.diag(1. / np.maximum(np.sqrt(np.diag(moment)), activation_floor)) / np.sqrt(count)
    elif geometry == 'whiten':
        eigenvalues, eigenvectors = np.linalg.eigh(moment)
        # Roundoff can make an exactly singular moment weakly negative.  The
        # positive ridge keeps its inverse sqrt full-rank; no mode is dropped.
        inverse_scales = 1. / np.sqrt(np.maximum(eigenvalues, 0) + ridge)
        transform = (eigenvectors * inverse_scales) @ eigenvectors.T / np.sqrt(count)
    else:
        raise ValueError(f'Unknown geometry: {geometry}')
    transform = transform.astype(np.float32)
    singular_values = np.linalg.svd(transform.astype(np.float64), compute_uv=False)
    rank = int(np.linalg.matrix_rank(transform.astype(np.float64)))
    if rank != count or singular_values[-1] <= 0 or not np.isfinite(transform).all():
        raise ValueError('Coordinate feature transform lost full rank')
    realized = transform.astype(np.float64)
    expected_response_rms = float(np.sqrt(np.trace(realized.T @ moment @ realized)))
    gram_eigenvalues = np.linalg.eigvalsh(moment)
    return transform, dict(feature_count=count, transform_rank=rank,
        uncentered_moment_min_eigenvalue=float(gram_eigenvalues[0]),
        uncentered_moment_max_eigenvalue=float(gram_eigenvalues[-1]),
        ridge=ridge if geometry == 'whiten' else None,
        ridge_fraction=ridge_fraction if geometry == 'whiten' else None,
        activation_rms_floor=activation_floor,
        transform_min_singular_value=float(singular_values[-1]),
        transform_max_singular_value=float(singular_values[0]),
        condition_number=float(singular_values[0]/singular_values[-1]),
        input_activation_rms=np.sqrt(np.diag(moment)).tolist(),
        expected_response_rms_per_unit_iid_coordinate_std=expected_response_rms,
        response_note=('For rms/whiten this is <= 1 before target scaling; regularization can reduce it. '
                       'It describes the fixed original activations, not nonlinear simultaneous edits.'),
        centered=False, dropped_modes=0, labels_used=False)


class GlobalCoordinates:
    """A fixed full-dimensional affine parameter map rooted at the checkpoint.

    Coordinate order (canonical NumPy C-order) is b1[A], W2[A,:], b2[B],
    W3[B,:].  ``identity`` gives one raw delta per permitted scalar. ``rms``
    and ``whiten`` apply fixed, invertible transforms within those permissions.
    The default hidden/head response target is 1; a positive scale multiplier
    can be set through hidden_response_scale/head_response_scale.  For W2,
    hidden_target='preactivation_std' optionally multiplies each output column
    by its original preactivation std with a 0.05 floor. Bias axes use original
    preactivation std, also floored. No centering-induced bias is added.
    """
    def __init__(self, x, y, reference, masks, config):
        self.first_sources, self.second_sources = _validate_permissions(reference, masks)
        if (not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != 784
                or x.dtype != np.dtype(np.float32) or len(x) == 0 or not np.isfinite(x).all()):
            raise ValueError('Expected finite float32 repair inputs with shape (n,784)')
        if (not isinstance(y, np.ndarray) or y.shape != (len(x),)
                or not np.issubdtype(y.dtype, np.integer) or not np.isin(y, np.arange(10)).all()):
            raise ValueError('Expected integer repair labels in 0..9')
        self.x, self.y = x, y
        self.base = {name: value.copy() for name, value in reference.items()}
        for value in self.base.values():
            value.setflags(write=False)
        self.config = dict(config)
        self.geometry = str(config.get('geometry', 'whiten'))
        self.cache_mode = str(config.get('cache_mode', 'fused'))
        if self.cache_mode not in ('fused', 'delta'):
            raise ValueError('cache_mode must be fused or delta')
        activation_floor = float(config.get('activation_floor', .05))
        ridge_fraction = float(config.get('gram_ridge_fraction', .03))
        hidden_scale = float(config.get('hidden_response_scale', 1.))
        head_scale = float(config.get('head_response_scale', 1.))
        if not all(np.isfinite(v) and v > 0 for v in (activation_floor,ridge_fraction,hidden_scale,head_scale)):
            raise ValueError('Geometry scales and floors must be finite and positive')
        self.z1, self.h1, self.z2, self.h2, self.logits0 = forward(self.base, x)
        first, second = self.first_sources, self.second_sources
        self.h1_sources0 = self.h1[:, first].copy()
        self.z1_sources0 = self.z1[:, first].copy()
        self.b1_base = self.base['b1'][first].copy()
        self.b2_base = self.base['b2'][second].copy()
        self.w2_base = self.base['W2'][first, :].copy()
        self.w3_base = self.base['W3'][second, :].copy()
        self.first_transform, first_meta = _feature_transform(
            self.h1_sources0, self.geometry, activation_floor, ridge_fraction)
        self.second_transform, second_meta = _feature_transform(
            self.h2[:, second], self.geometry, activation_floor, ridge_fraction)
        hidden_target = str(config.get('hidden_target', 'unit'))
        if hidden_target not in ('unit','preactivation_std'):
            raise ValueError('hidden_target must be unit or preactivation_std')
        if self.geometry == 'identity':
            self.first_bias_scale = np.ones(len(first), dtype=np.float32)
            self.second_bias_scale = np.ones(len(second), dtype=np.float32)
            self.hidden_target_scale = np.ones(100, dtype=np.float32)
            self.head_target_scale = np.ones(10, dtype=np.float32)
        else:
            self.first_bias_scale = np.maximum(self.z1[:,first].std(0), .05).astype(np.float32)
            self.second_bias_scale = np.maximum(self.z2[:,second].std(0), .05).astype(np.float32)
            self.hidden_target_scale = (np.maximum(self.z2.std(0), .05) if hidden_target=='preactivation_std'
                                        else np.ones(100,dtype=np.float32)).astype(np.float32)*hidden_scale
            self.head_target_scale = np.full(10,head_scale,dtype=np.float32)
        self.slices = {}
        offset = 0
        for name,width in (('b1',len(first)),('W2',len(first)*100),('b2',len(second)),('W3',len(second)*10)):
            self.slices[name] = slice(offset,offset+width)
            offset += width
        self.dimension = offset
        allowed = sum(int(mask.sum()) for mask in masks.values())
        if self.dimension != allowed:
            raise ValueError('Full search dimension does not equal all allowed scalar parameters')
        # This fixed residual makes each proposal require one 10k x 23 x 100
        # product rather than two. h1_new @ W2_new includes db1*dW2 interaction.
        self.fixed_second = self.z2-self.h1_sources0@self.w2_base
        full_rank = (len(first) + first_meta['transform_rank']*100
                     + len(second) + second_meta['transform_rank']*10)
        self.metadata = dict(dimension=self.dimension,allowed_parameters=allowed,
            full_parameter_map_rank=full_rank,geometry=self.geometry,cache_mode=self.cache_mode,
            coordinate_order=['b1[A]','W2[A,:] C-order','b2[B]','W3[B,:] C-order'],
            coordinate_groups={name:[sl.start,sl.stop] for name,sl in self.slices.items()},
            allowed_first_sources=first.tolist(),allowed_second_sources=second.tolist(),
            localization_calls=0,neuron_ranking=False,per_proposal_shortlist=False,
            all_allowed_parameters_searchable_in_every_proposal=True,
            geometry_fixed_at_original_checkpoint=True,geometry_uses_labels=False,
            geometry_uses_activations=self.geometry!='identity',
            geometry_examples=len(y),subset_objective_supported=True,
            subset_note='Indices only subset cached forward tensors and labels; geometry remains fixed on all original repair examples',
            geometry_uses_loss_gradients=False,analytic_parameter_fits=0,
            forbidden_bias_compensation=False,
            hidden_target=hidden_target if self.geometry!='identity' else 'raw parameter identity',
            hidden_response_target_scale=self.hidden_target_scale.tolist(),
            head_response_target_scale=self.head_target_scale.tolist(),
            first_bias_scale=self.first_bias_scale.tolist(),second_bias_scale=self.second_bias_scale.tolist(),
            W2_geometry=first_meta,W3_geometry=second_meta,
            W2_response_rms_per_unit_coordinate_std=(self.hidden_target_scale*first_meta['expected_response_rms_per_unit_iid_coordinate_std']).tolist(),
            W3_response_rms_per_unit_coordinate_std=(self.head_target_scale*second_meta['expected_response_rms_per_unit_iid_coordinate_std']).tolist(),
            prediction='All interactions between allowed bias and weight edits are included; W1 and b3 are unchanged')
        self._last_indices = None
        self._last_subset = None

    def _theta(self, theta):
        theta = np.asarray(theta,dtype=np.float32)
        if theta.shape != (self.dimension,) or not np.isfinite(theta).all():
            raise ValueError('Expected a finite full-dimensional coordinate vector')
        return theta

    def _assigned(self, theta):
        b1 = self.b1_base + self.first_bias_scale*theta[self.slices['b1']]
        w2_coordinates = theta[self.slices['W2']].reshape(len(self.first_sources),100)
        w2 = self.w2_base + (self.first_transform@w2_coordinates)*self.hidden_target_scale
        b2 = self.b2_base + self.second_bias_scale*theta[self.slices['b2']]
        w3_coordinates = theta[self.slices['W3']].reshape(len(self.second_sources),10)
        w3 = self.w3_base + (self.second_transform@w3_coordinates)*self.head_target_scale
        return b1,w2,b2,w3

    def _subset(self, indices):
        if indices is None:
            return dict(z1=self.z1_sources0,h1=self.h1_sources0,z2=self.z2,
                        fixed_second=self.fixed_second,logits0=self.logits0,y=self.y)
        indices = np.asarray(indices)
        if (indices.ndim!=1 or len(indices)==0 or not np.issubdtype(indices.dtype,np.integer)
                or indices.min()<0 or indices.max()>=len(self.y)):
            raise ValueError('Subset indices must be a nonempty one-dimensional integer array in repair range')
        if self._last_indices is not None and np.array_equal(indices,self._last_indices):
            return self._last_subset
        self._last_indices = indices.astype(np.int64,copy=True)
        self._last_subset = dict(z1=self.z1_sources0[indices],h1=self.h1_sources0[indices],
            z2=self.z2[indices],fixed_second=self.fixed_second[indices],
            logits0=self.logits0[indices],y=self.y[indices])
        return self._last_subset

    def logits(self, theta, indices=None):
        theta = self._theta(theta)
        cached = self._subset(indices)
        if not np.any(theta):
            return cached['logits0']
        b1,w2,b2,w3 = self._assigned(theta)
        h1_sources = np.maximum(cached['z1']+(b1-self.b1_base),0)
        if self.cache_mode == 'fused':
            pre2 = cached['fixed_second']+h1_sources@w2
        else:
            pre2 = cached['z2']+(h1_sources-cached['h1'])@self.w2_base
            pre2 += h1_sources@(w2-self.w2_base)
        pre2[:,self.second_sources] += b2-self.b2_base
        h2 = np.maximum(pre2,0)
        # The complete new final matrix includes new-H2 * new-W3 interaction.
        final_weights = self.base['W3'].copy()
        final_weights[self.second_sources,:] = w3
        return h2@final_weights+self.base['b3']

    def evaluate(self, theta, indices=None):
        return score(self.logits(theta,indices),self._subset(indices)['y'],'ce')

    def materialize(self, theta):
        theta = self._theta(theta)
        result = {name: values.copy() for name,values in self.base.items()}
        if not np.any(theta):
            return result
        b1,w2,b2,w3 = self._assigned(theta)
        result['b1'][self.first_sources] = b1
        result['W2'][self.first_sources,:] = w2
        result['b2'][self.second_sources] = b2
        result['W3'][self.second_sources,:] = w3
        return result
