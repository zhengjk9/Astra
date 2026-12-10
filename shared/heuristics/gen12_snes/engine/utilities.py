"""Gen9 rank utilities used unchanged by Gen12 SNES."""
import numpy as np

def _rank_utilities(losses):
    """Maximization utilities assigned to ascending losses; tied ranks averaged."""
    losses = np.asarray(losses, dtype=np.float64)
    size = len(losses)
    ranks = np.arange(1, size + 1, dtype=np.float64)
    raw = np.maximum(0.0, np.log(size / 2.0 + 1.0) - np.log(ranks))
    utility = np.empty(size, dtype=np.float64)
    utility[np.argsort(losses, kind="stable")] = raw / raw.sum() - 1.0 / size
    _, groups, counts = np.unique(losses, return_inverse=True, return_counts=True)
    for group in np.flatnonzero(counts > 1):
        mask = groups == group
        utility[mask] = utility[mask].mean()
    return utility

