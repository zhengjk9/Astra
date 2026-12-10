"""CIFAR-100 method dispatcher. --help does not load models or contact services."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description='CIFAR-100 constrained ViT repair')
    parser.add_argument('--method', required=True, choices=['heuristics','weightcode_astra'])
    parser.add_argument('--task', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--initial-checkpoint'); parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    # Parse just the method to expose method-specific options without importing heavy dependencies.
    raw = list(sys.argv[1:] if argv is None else argv)
    method_parser = argparse.ArgumentParser(add_help=False)
    method_parser.add_argument('--method')
    method = method_parser.parse_known_args(raw)[0].method
    if method == 'heuristics':
        parser.add_argument('--algorithm', required=True, choices=['adam','differential_evolution','birdnn_snes'])
        group = parser.add_mutually_exclusive_group()
        group.add_argument('--selection'); group.add_argument('--parameters', nargs='+')
        parser.add_argument('--algorithm-config')
        parser.add_argument('--seed', type=int, default=0)
        parser.add_argument('--training-data', choices=['train','diagnostic'])
        parser.add_argument('--steps', type=int); parser.add_argument('--learning-rate', type=float)
        parser.add_argument('--eval-every', type=int, default=argparse.SUPPRESS)
        parser.add_argument('--max-evaluations', type=int, default=41)
        parser.add_argument('--radius', type=float, default=0.01)
        parser.add_argument('--objective', choices=['score','accuracy','cross_entropy'], default='score')
    elif method == 'weightcode_astra':
        parser.add_argument('--forward-batch-size', type=int, default=8)
        parser.add_argument('--checks', type=int, default=100)
        parser.add_argument('--max-forwards', type=int, default=3000)
        parser.add_argument('--max-cells', type=int, default=1500)
        parser.add_argument('--max-turns', type=int, default=2500)
        parser.add_argument('--wall-minutes', type=float, default=1200)
        parser.add_argument('--program-timeout', type=float, default=300)
        parser.add_argument('--cell-timeout', type=float, default=300)
        parser.add_argument('--max-changed-frac', type=float, default=.2)
        parser.add_argument('--max-rel-frob', type=float, default=.5)
        parser.add_argument('--positive-group-weight', type=float, default=1.)
        parser.add_argument('--negative-group-weight', type=float, default=1.)
        parser.add_argument('--profile'); parser.add_argument('--dry-run', action='store_true')
    args = vars(parser.parse_args(raw))
    method = args.pop('method')
    if method == 'heuristics':
        if args['algorithm'] == 'birdnn_snes' and 'eval_every' in args:
            parser.error('--eval-every applies to Adam; birdnn_snes checks generation champions')
        for key in ('selection','algorithm_config'):
            if args[key]:
                args[key] = json.loads(Path(args[key]).read_text())
                if args['algorithm'] == 'birdnn_snes' and not isinstance(args[key], dict):
                    parser.error(f'--{key.replace("_", "-")} expects a JSON object')
        config = args['algorithm_config'] or {}
        for key in ('steps','learning_rate'):
            value = args.pop(key)
            if value is not None:
                if args['algorithm'] != 'adam':
                    parser.error(f'--{key.replace("_", "-")} is Adam-only')
                config[key] = value
        args['algorithm_config'] = config
        from cifar100.heuristics.runner import run
    else:
        from cifar100.weightcode_astra.runner import run
    print(run(**args))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
