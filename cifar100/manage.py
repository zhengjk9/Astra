"""Resource preparation and frozen evaluation. Paths are relative to the cwd."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cifar100.common.start_catalog import REGISTERED_STARTS


def main(argv=None):
    parser = argparse.ArgumentParser(description='CIFAR-100 ViT experiment resources')
    commands = parser.add_subparsers(dest='command', required=True)
    data = commands.add_parser('prepare-data')
    data.add_argument('--source', required=True); data.add_argument('--output', required=True)
    data.add_argument('--seed', type=int, default=0); data.add_argument('--download', action='store_true')
    train = commands.add_parser('finetune')
    train.add_argument('--data-root', required=True); train.add_argument('--output', required=True)
    train.add_argument('--pretrained', default='/home/szj/data/hf_models/vit-base-patch16-224-in21k')
    train.add_argument('--training-args', help='JSON file of Hugging Face TrainingArguments')
    train.add_argument('--resume-from-checkpoint')
    train.add_argument('--target-accuracy', type=float, help='Stop when full monitored split top-1 reaches this fraction')
    train.add_argument('--monitor-split', choices=['validation', 'test'], default='validation')
    imp = commands.add_parser('import-checkpoint', help='Seal a local HF CIFAR-100 checkpoint as an explicit starting point')
    imp.add_argument('--checkpoint', required=True); imp.add_argument('--output', required=True)
    diagnostic = commands.add_parser('prepare-diagnostic')
    diagnostic.add_argument('--data-root', required=True); diagnostic.add_argument('--ids', required=True)
    diagnostic.add_argument('--output', required=True)
    commands.add_parser('list-starts', help='List registered checkpoints and their measured accuracies')
    task = commands.add_parser('prepare-task')
    for field in ('data-root', 'diagnostic', 'output'):
        task.add_argument('--'+field, required=True)
    start = task.add_mutually_exclusive_group(required=True)
    start.add_argument('--checkpoint', help='Path to a sealed CIFAR-100 checkpoint')
    start.add_argument('--starting-point', choices=REGISTERED_STARTS, help='Registered checkpoint name')
    task.add_argument('--device', default='auto'); task.add_argument('--batch-size', type=int, default=32)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--run', required=True); evaluate.add_argument('--device', default='auto')
    evaluate.add_argument('--batch-size', type=int, default=32)
    replay = commands.add_parser('replay-localization')
    replay.add_argument('--record', required=True); replay.add_argument('--output', required=True)
    replay.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args(argv)
    if args.command == 'prepare-data':
        from cifar100.common.data import prepare_data
        result = prepare_data(args.source, args.output, seed=args.seed, download=args.download)
    elif args.command == 'finetune':
        from cifar100.finetune import finetune
        options = json.loads(Path(args.training_args).read_text()) if args.training_args else None
        result = finetune(args.data_root, args.output, pretrained=args.pretrained, training_args=options,
                          resume_from_checkpoint=args.resume_from_checkpoint,
                          target_accuracy=args.target_accuracy, monitor_split=args.monitor_split)
    elif args.command == 'import-checkpoint':
        from cifar100.common.model import load_pretrained, save_checkpoint
        from transformers import ViTConfig
        config = ViTConfig.from_pretrained(args.checkpoint, local_files_only=True)
        if config.num_labels != 100 or 'ViTForImageClassification' not in (config.architectures or []):
            parser.error('Import requires a fine-tuned 100-class ViT; use finetune for the pretrained backbone')
        model, processor = load_pretrained(args.checkpoint)
        result = save_checkpoint(model, processor, args.output, metadata={'source': str(Path(args.checkpoint).resolve())})
    elif args.command == 'prepare-diagnostic':
        import numpy as np
        from cifar100.common.tasks import prepare_diagnostic
        ids = np.load(args.ids, allow_pickle=False) if Path(args.ids).suffix == '.npy' else json.loads(Path(args.ids).read_text())
        result = prepare_diagnostic(args.data_root, args.output, ids=ids)
    elif args.command == 'list-starts':
        from cifar100.common.start_catalog import CIFAR100_ROOT
        print(json.dumps([
            {'name': name, **entry, 'checkpoint': str(CIFAR100_ROOT / entry['checkpoint'])}
            for name, entry in REGISTERED_STARTS.items()
        ], indent=2))
        return 0
    elif args.command == 'prepare-task':
        from cifar100.common.tasks import prepare_task
        try:
            result = prepare_task(args.data_root, args.checkpoint, args.diagnostic, args.output,
                                  starting_point=args.starting_point, device=args.device,
                                  batch_size=args.batch_size)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
    elif args.command == 'replay-localization':
        from mnist.weightcode_astra.localization import replay_record
        from mnist.weightcode_astra.upstream.weightcode.harness.jsonio import append_jsonl
        result = replay_record(args.record, args.output, timeout=args.timeout,
            before_forward=lambda samples: append_jsonl(Path(args.output) / 'forward_calls.jsonl', {'samples': samples}))
        print(json.dumps({'status': result['status'], 'error': result['error']}))
        return int(result['status'] != 'verified')
    else:
        from cifar100.common.evaluation import evaluate_run
        result = evaluate_run(args.run, device=args.device, batch_size=args.batch_size)
        print(json.dumps({s: {'base': m['base']['accuracy'], 'final': m['final']['accuracy']}
                          for s,m in result['splits'].items()})); return 0
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
