"""Bitwise permission audit extracted from Gen11."""
import numpy as np
from .io import TORCH_SHAPES, KEY_MAP, CANONICAL_SHAPES

class SelectionViolation(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report

def _keys(value, required, label):
    if not isinstance(value, dict) or set(value) != set(required):
        raise ValueError(f'{label}: incorrect keys')

def _validate_masks(masks):
    _keys(masks, CANONICAL_SHAPES, 'canonical masks')
    for name, shape in CANONICAL_SHAPES.items():
        value = masks[name]
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.dtype(bool):
            raise ValueError(f'{name}: mask must be a boolean array of shape {shape}')


def _validate_model(model, label):
    _keys(model, CANONICAL_SHAPES, label)
    for name, shape in CANONICAL_SHAPES.items():
        value = model[name]
        if (not isinstance(value, np.ndarray) or value.shape != shape
                or value.dtype != np.dtype(np.float32) or not np.isfinite(value).all()):
            raise ValueError(f'{label}.{name}: expected finite float32 array of shape {shape}')


def audit_model_changes(before, after, masks, *, raise_on_violation=True):
    """Audit final or intermediate actual weights against the permission mask.

    Comparison is bitwise float32, including signed zero.  By default any
    forbidden change raises SelectionViolation whose .report contains details.
    This function audits and never silently projects, repairs or changes arrays.
    """
    _validate_masks(masks)
    _validate_model(before, 'before')
    _validate_model(after, 'after')
    details = {}
    for name, shape in CANONICAL_SHAPES.items():
        first = np.ascontiguousarray(before[name])
        second = np.ascontiguousarray(after[name])
        changed = first.view(np.uint32).reshape(shape) != second.view(np.uint32).reshape(shape)
        forbidden = changed & ~masks[name]
        delta = np.abs(second.astype(np.float64)-first.astype(np.float64))
        details[name] = dict(total=int(first.size), allowed=int(masks[name].sum()),
            changed_total=int(changed.sum()), changed_allowed=int((changed & masks[name]).sum()),
            changed_forbidden=int(forbidden.sum()), forbidden_bitwise_equal=not bool(forbidden.any()),
            max_abs_change=float(delta.max()),
            max_abs_forbidden_change=float(delta[~masks[name]].max()) if (~masks[name]).any() else 0.0)
    report = dict(passed=all(v['forbidden_bitwise_equal'] for v in details.values()),
                  comparison='float32 bit patterns, including signed zero',
                  total_parameters=sum(v['total'] for v in details.values()),
                  allowed_parameters=sum(v['allowed'] for v in details.values()),
                  changed_allowed=sum(v['changed_allowed'] for v in details.values()),
                  changed_forbidden=sum(v['changed_forbidden'] for v in details.values()),
                  parameters=details)
    if not report['passed'] and raise_on_violation:
        bad = ', '.join(f"{k}: {v['changed_forbidden']}" for k, v in details.items()
                        if v['changed_forbidden'])
        raise SelectionViolation('Forbidden scalar changes detected: '+bad, report)
    return report

