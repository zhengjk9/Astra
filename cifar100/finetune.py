"""Trainer-based full ViT fine-tuning, following the official HF image example."""
from pathlib import Path
import numpy as np
from .common.artifacts import run_directory, write_json, sha256
from .common.data import DataStore, collate
from .common.model import load_pretrained, save_checkpoint, DEFAULT_PRETRAINED

REFERENCE = 'https://github.com/huggingface/transformers/blob/v4.57.1/examples/pytorch/image-classification/run_image_classification.py'


def finetune(data_root, output, *, pretrained=DEFAULT_PRETRAINED, training_args=None, resume_from_checkpoint=None,
             target_accuracy=None, monitor_split='validation'):
    from transformers import Trainer, TrainingArguments, set_seed
    import transformers
    if monitor_split not in ('validation', 'test'):
        raise ValueError('monitor_split must be validation or test')
    if target_accuracy is not None and not 0 <= target_accuracy <= 1:
        raise ValueError('target_accuracy must be between 0 and 1')
    data = DataStore(data_root)
    options = {'num_train_epochs': 3, 'learning_rate': 5e-5, 'per_device_train_batch_size': 16,
               'per_device_eval_batch_size': 32, 'eval_strategy': 'epoch', 'save_strategy': 'epoch',
               'optim': 'adamw_torch', 'report_to': 'none', 'remove_unused_columns': False,
               'seed': 0, 'save_total_limit': 3, **(training_args or {})}
    if options.get('load_best_model_at_end') or options.get('push_to_hub'):
        raise ValueError('Export last and explicit Trainer checkpoints; automatic best loading/publishing is disabled')
    if 'output_dir' in options:
        raise ValueError('Set output via the framework output argument')
    options.update(remove_unused_columns=False, report_to='none')
    if target_accuracy is not None and options['eval_strategy'] == 'no':
        raise ValueError('Target stopping requires evaluation')
    set_seed(options['seed'])
    model, processor = load_pretrained(pretrained, classes=data.classes, seed=options['seed'])
    config = {'method': 'finetune', 'data_root': str(data.root), 'data_identity': data.identity,
              'pretrained': str(Path(pretrained).resolve()), 'training_args': options,
              'reference': REFERENCE, 'transformers_version': transformers.__version__,
              'monitor_split': monitor_split, 'target_accuracy': target_accuracy,
              'test_used_for_stopping': monitor_split == 'test' and target_accuracy is not None,
              'resume_from_checkpoint': str(resume_from_checkpoint) if resume_from_checkpoint else None}
    with run_directory(output, config) as root:
        args = TrainingArguments(output_dir=str(root / 'trainer'), **options)
        from .training_progress import TrainingProgress
        progress = TrainingProgress(root, target_accuracy, monitor_split)
        trainer = Trainer(model=model, args=args, data_collator=collate, processing_class=processor,
            train_dataset=data.dataset('train', processor, training=True),
            eval_dataset=data.dataset(monitor_split, processor), callbacks=[progress],
            compute_metrics=lambda p: {'accuracy': float((np.argmax(p.predictions, axis=-1) == p.label_ids).mean())})
        trained = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        trainer.save_state()
        # Trainer retains optimizer/RNG checkpoints; this export is an explicit candidate start.
        save_checkpoint(model.float(), processor, root / 'last', metadata={'data_identity': data.identity,
            'kind': 'finetuned', 'global_step': trainer.state.global_step, 'epoch': trainer.state.epoch,
            'monitor_split': monitor_split, 'accuracy': progress.accuracy,
            'source': config['pretrained']})
        progress.write(trainer.state, status='completed')
        write_json(root / 'summary.json', {'global_step': trainer.state.global_step, 'metrics': trained.metrics,
            'epoch': trainer.state.epoch, 'target_accuracy': target_accuracy,
            'target_reached': progress.reached, 'monitor_split': monitor_split,
            'accuracy': progress.accuracy, 'best_accuracy': progress.best_accuracy,
            'stop_reason': 'target_reached' if progress.reached else 'training_budget_exhausted',
            'last_checkpoint': 'last', 'checkpoint_sha256': sha256(root / 'last/checkpoint.json'),
            'starting_point_selection': 'deferred_to_experimenter'})
    return root
