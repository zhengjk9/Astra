"""Durable progress and optional accuracy-based stopping on a declared split."""
import json
from datetime import datetime, timezone
from pathlib import Path
from transformers import TrainerCallback
from .common.artifacts import write_json


class TrainingProgress(TrainerCallback):
    def __init__(self, root, target_accuracy=None, monitor_split='validation'):
        self.root = Path(root)
        self.target = target_accuracy
        self.split = monitor_split
        self.accuracy = self.best_accuracy = None
        self.reached = False
        self.evaluation_step = None

    def write(self, state, status='running'):
        if not state.is_world_process_zero:
            return
        write_json(self.root / 'progress.json', {
            'status': status, 'updated_at': datetime.now(timezone.utc).isoformat(),
            'global_step': state.global_step, 'epoch': state.epoch,
            'max_steps': state.max_steps, 'monitor_split': self.split,
            'accuracy': self.accuracy, 'evaluation_step': self.evaluation_step,
            'best_accuracy': self.best_accuracy, 'target_accuracy': self.target,
            'target_reached': self.reached,
        })

    def on_train_begin(self, args, state, control, **kwargs):
        self.write(state)

    def on_log(self, args, state, control, **kwargs):
        self.write(state)

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        self.accuracy = float(metrics['eval_accuracy'])
        self.evaluation_step = state.global_step
        self.best_accuracy = max(self.best_accuracy or 0., self.accuracy)
        self.reached = self.target is not None and self.accuracy >= self.target
        if state.is_world_process_zero:
            with (self.root / 'evaluations.jsonl').open('a') as stream:
                stream.write(json.dumps({'global_step': state.global_step, 'epoch': state.epoch,
                                         'split': self.split, **metrics}) + '\n')
        if self.reached:
            control.should_training_stop = True
            control.should_save = True
        self.write(state, status='saving_target_checkpoint' if self.reached else 'running')
        return control
