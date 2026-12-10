"""Independent checkpoint/scope inputs; DE feedback and Adam last/best exports."""
from pathlib import Path
import math
import torch
from torch.utils.data import DataLoader
from shared.heuristics.api import WeightSearch
from shared.heuristics.adam.api import AdamTraining
from ..common.artifacts import run_directory, write_json, sha256
from ..common.data import collate
from ..common.tasks import RepairTask
from ..common.model import save_checkpoint
from ..common.evaluation import ValidationEvaluator


def freeze(root, model, processor, *, metadata=None):
    save_checkpoint(model, processor, root / 'model', metadata=metadata)
    write_json(root / 'frozen.json', {name: sha256(root / name / 'checkpoint.json') for name in ('model','starting_model')})


def run(task, output, *, algorithm, initial_checkpoint=None, selection=None, parameters=None,
        algorithm_config=None, training_data=None, batch_size=32, device='auto', seed=0,
        eval_every=100, max_evaluations=41, radius=0.01, objective='score'):
    task = task if isinstance(task, RepairTask) else RepairTask(task)
    if type(batch_size) is not int or batch_size < 1 or type(seed) is not int or seed < 0:
        raise ValueError('Positive batch size and nonnegative seed required')
    if algorithm not in ('adam','differential_evolution','birdnn_snes'):
        raise ValueError('Unknown algorithm')
    if objective not in ('score','accuracy','cross_entropy'):
        raise ValueError('Unknown objective')
    if algorithm == 'birdnn_snes':
        from .birdnn_snes import validate_config
        algorithm_config = validate_config(algorithm_config)
        if type(max_evaluations) is not int or max_evaluations < 1:
            raise ValueError('birdnn_snes requires a positive integer evaluation budget')
        if isinstance(radius, bool) or not math.isfinite(radius) or radius <= 0:
            raise ValueError('birdnn_snes requires a positive finite radius')
        if training_data is None:
            training_data = 'diagnostic'
        if training_data not in ('train', 'diagnostic'):
            raise ValueError('birdnn_snes requires training_data=train|diagnostic')
    model, processor = task.starting_model(initial_checkpoint)
    if algorithm == 'adam':
        if training_data not in ('train','diagnostic') or type(eval_every) is not int or eval_every < 1:
            raise ValueError('Adam requires training_data=train|diagnostic and positive eval_every')
        plan = AdamTraining(model, selection=selection, parameters=parameters, config=algorithm_config, device=device)
    elif algorithm == 'differential_evolution':
        plan = WeightSearch(model, selection=selection, parameters=parameters, algorithm_config=algorithm_config,
                            radius=radius, max_evaluations=max_evaluations, seed=seed)
    config = {'method': 'heuristics', 'algorithm': algorithm, 'task': str(task.root),
        'task_sha256': sha256(task.root / 'task.json'), 'data_root': str(task.data.root),
        'data_identity': task.data.identity, 'initial_checkpoint': str(initial_checkpoint) if initial_checkpoint else None,
        'training_data': training_data, 'batch_size': batch_size, 'device': str(device), 'seed': seed,
        'algorithm_config': algorithm_config if algorithm == 'birdnn_snes' else plan.config, 'eval_every': eval_every if algorithm == 'adam' else None,
        'max_evaluations': max_evaluations if algorithm != 'adam' else None,
        'radius': radius if algorithm != 'adam' else None, 'objective': objective if algorithm != 'adam' else 'training_cross_entropy'}
    with run_directory(output, config) as root:
        (root / 'logs').mkdir()
        save_checkpoint(model, processor, root / 'starting_model', metadata={'task': str(task.root)})
        if algorithm == 'birdnn_snes':
            from .birdnn_adapter import repair_head
            summary = repair_head(root, model, processor, task, selection=selection,
                parameters=parameters, training_data=training_data, batch_size=batch_size,
                device=device, seed=seed, radius=radius, max_evaluations=max_evaluations,
                config=algorithm_config, objective=objective)
            freeze(root, model, processor, metadata={'algorithm': algorithm, 'selected': 'validation'})
            write_json(root / 'summary.json', summary)
            return root
        # Always use the complete validation split; diagnostic choices never change this dataset.
        evaluator = ValidationEvaluator(model, task.data.dataset('validation', processor), device=device,
            batch_size=batch_size, log_path=root / 'logs/validation.jsonl',
            max_calls=max_evaluations if algorithm != 'adam' else None)
        if algorithm == 'adam':
            write_json(root / 'selection.json', plan.scope.selection)
            write_json(root / 'parameter_scope.json', plan.scope.metadata())
            dataset = (task.data.dataset('train', processor) if training_data == 'train'
                       else task.diagnostic_dataset(processor))
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate,
                                generator=torch.Generator().manual_seed(seed))
            write_json(root / 'training_data.json', {'source': training_data, 'ids': dataset.ids.tolist(),
                                                     'augmentation': False, 'model_mode': 'eval_with_autograd'})
            best = {'step': 0, 'accuracy': evaluator.baseline['accuracy']}
            save_checkpoint(model, processor, root / 'best', metadata=best)
            def on_step(step, current):
                if step % eval_every and step != plan.config['steps']:
                    return
                metrics = evaluator.evaluate(current)
                if metrics['accuracy'] > best['accuracy']:
                    best.update(step=step, accuracy=metrics['accuracy'])
                    save_checkpoint(current, processor, root / 'best', metadata=best, replace=True)
            result = plan.run(loader, lambda m, b: torch.nn.functional.cross_entropy(
                m(pixel_values=b['pixel_values']).logits, b['labels']),
                log_path=root / 'logs/training.jsonl', on_step=on_step)
            save_checkpoint(result.model, processor, root / 'last', metadata={'step': plan.config['steps']})
            from ..common.model import load_checkpoint
            winner, _ = load_checkpoint(root / 'best')
            freeze(root, winner, processor, metadata={'selected': 'best', **best})
            write_json(root / 'summary.json', {**result.summary, 'selection_policy': 'best_validation_top1',
                'best': best, 'validation_queries': evaluator.calls, 'baseline_queries': 1,
                'last_checkpoint': 'last', 'best_checkpoint': 'best'})
        else:
            write_json(root / 'selection.json', plan.space.selection)
            write_json(root / 'search_space.json', plan.space.metadata())
            result = plan.run(evaluator.evaluate, direction='minimize' if objective == 'cross_entropy' else 'maximize',
                              objective=objective, log_path=root / 'logs/search.jsonl')
            freeze(root, result.model, processor)
            write_json(root / 'summary.json', {**result.summary, 'validation_queries': evaluator.calls, 'baseline_queries': 1})
            if result.optimization is not None:
                write_json(root / 'optimizer_result.json', result.optimization.to_dict())
    return root
