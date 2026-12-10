"""File-based handoff; budget translation is outside the unchanged engine."""
from pathlib import Path


def optimize_weights(*, initial_checkpoint, selection, data, output,
                     algorithm_config=None, max_evaluations=3073, seed=0,
                     resume_state=None, check_only=False):
    """Run original Gen12 with explicit fitness data and JSON selection paths.

    max_evaluations includes one starting-model score, as in DE. The remaining
    budget is the original cumulative SNES cap (including on resume). Only
    complete generations run; initialization/audit forwards remain outside it.
    algorithm_config is an optional JSON file path. Paths are relative to cwd.
    This interface deliberately retains CE, whitening and unbounded deltas;
    it is not the bounded scalar-callback WeightSearch interface.
    """
    if type(max_evaluations) is not int or max_evaluations < 2:
        raise ValueError('max_evaluations must be an integer >= 2 including baseline')
    from .engine.run import main
    args = ['--checkpoint', str(initial_checkpoint), '--selection', str(selection),
            '--data', str(data), '--output', str(output),
            '--budget', str(max_evaluations - 1), '--seed', str(seed)]
    for flag, value in (('--config', algorithm_config), ('--resume-state', resume_state)):
        if value is not None:
            args.extend([flag, str(value)])
    if check_only:
        args.append('--check-only')
    main(args)
    return Path(output).resolve()
