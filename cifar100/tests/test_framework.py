import json
from pathlib import Path
import numpy as np
import pytest
import torch
pytest.importorskip('transformers')
from cifar100.common.data import DataStore
from cifar100.common.artifacts import read_json
from cifar100.common.model import params_numpy, load_checkpoint, save_checkpoint
from cifar100.common.inference import vit_forward, sandbox_source, module_names
from cifar100.common.tasks import prepare_diagnostic


def test_disjoint_reproducible_partition_and_selector(data_root, tmp_path):
    data = DataStore(data_root)
    assert data.manifest['counts'] == {'train':6, 'validation':2, 'test':4}
    assert not np.intersect1d(data.ids('train'),data.ids('validation')).size
    path = prepare_diagnostic(data_root,tmp_path/'selected',selector=lambda d:d.ids('train')[::2])
    assert len(np.load(path/'ids.npy')) == 3
    with pytest.raises(ValueError,match='training split'):
        prepare_diagnostic(data_root,tmp_path/'leak',ids=data.ids('validation'))
    with pytest.raises(ValueError):
        prepare_diagnostic(data_root,tmp_path/'duplicates',ids=[int(data.ids('train')[0])]*2)
    labels = np.load(data_root/'train_labels.npy'); labels[0] = 4
    np.save(data_root/'train_labels.npy',labels)
    with pytest.raises(ValueError,match='integrity'):
        DataStore(data_root)


def test_each_layer_and_internal_outputs_match_torch(tiny_model):
    model,_=tiny_model
    x=torch.randn(2,3,16,16)
    recorded={}; hooks=[]
    for name,module in model.named_modules():
        if name in module_names(model.config.to_dict()):
            def capture(module, inputs, output, name=name):
                if isinstance(output,tuple): output=output[0]
                if hasattr(output,'last_hidden_state'): output=output.last_hidden_state
                if isinstance(output,torch.Tensor): recorded[name]=output.detach().numpy().copy()
            hooks.append(module.register_forward_hook(capture))
    with torch.no_grad(): expected=model(pixel_values=x,output_attentions=True).logits.numpy()
    for h in hooks:h.remove()
    actual=vit_forward(params_numpy(model),x.numpy(),model.config.to_dict(),'all')
    np.testing.assert_allclose(actual['logits'],expected,atol=2e-6,rtol=2e-5)
    assert len(recorded)>25
    for name,value in recorded.items():
        np.testing.assert_allclose(actual['activations'][name],value,atol=2e-6,rtol=2e-5,err_msg=name)
    for i in range(2):
        assert actual['activations'][f'vit.encoder.layer.{i}'].shape==(2,5,24)
        assert actual['activations'][f'vit.encoder.layer.{i}.attention.attention.probabilities'].shape==(2,3,5,5)
    with pytest.raises(ValueError,match='Unknown'):
        vit_forward(params_numpy(model),x.numpy(),model.config.to_dict(),['nonexistent'])


def test_streaming_charges_actual_batches_and_validates_whole_pool(tiny_model,monkeypatch):
    import builtins
    model,_=tiny_model; namespace={}; calls=[]; pools=[]
    monkeypatch.setattr(builtins,'_weightcode_charge_forward',calls.append,raising=False)
    monkeypatch.setattr(builtins,'_weightcode_validate_forward',lambda p,x:pools.append(len(x)),raising=False)
    exec(sandbox_source(model.config.to_dict(),2),namespace)
    x=np.zeros((5,3,16,16),np.float32)
    outputs=list(namespace['iter_forward_activations'](params_numpy(model),x,modules=['vit.encoder.layer.0']))
    assert calls==[2,2,1] and pools==[5,5,5]
    assert [(v['start'],v['stop']) for v in outputs]==[(0,2),(2,4),(4,5)]
    assert set(outputs[0]['activations'])=={'vit.encoder.layer.0'}


def test_checkpoint_and_task_identity(task,tmp_path):
    assert task.spec['positive_count']==3 and task.spec['negative_count']==3
    model,processor=task.starting_model()
    p=save_checkpoint(model,processor,tmp_path/'roundtrip')
    loaded,_=load_checkpoint(p)
    for key,value in model.state_dict().items():
        assert torch.equal(value,loaded.state_dict()[key])
    spec=json.loads((p/'config.json').read_text());spec['num_hidden_layers']=4
    (p/'config.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='integrity'):
        load_checkpoint(p)


def test_de_preserves_excluded_weights_and_freezes(task,tmp_path):
    from cifar100.heuristics.runner import run
    from cifar100.common.evaluation import evaluate_run
    initial,_=task.starting_model()
    selection={'format':'heuristics.selection.v1','targets':[{'parameter':'classifier.bias','shape':[100],'indices':[0,1]}]}
    root=run(task,tmp_path/'de',algorithm='differential_evolution',selection=selection,
             algorithm_config={'population_size':4},max_evaluations=5,device='cpu',batch_size=2)
    final,_=load_checkpoint(root/'model')
    for name,value in initial.named_parameters():
        other=dict(final.named_parameters())[name]
        if name=='classifier.bias': assert torch.equal(value[2:],other[2:])
        else: assert torch.equal(value,other)
    assert read_json(root/'summary.json')['validation_queries']==5
    result=evaluate_run(root,device='cpu',batch_size=2)
    assert result['splits']['test']['final']['count']==4
    assert read_json(root/'state.json')['status']=='completed'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA Adam contract')
def test_adam_saves_best_and_last_separately(task,tmp_path,monkeypatch):
    from cifar100.heuristics import runner
    from cifar100.common.evaluation import ValidationEvaluator
    original=ValidationEvaluator.evaluate
    seen=[]
    def controlled(self,model):
        metrics=original(self,model)
        seen.append(model.classifier.bias.detach().cpu().clone())
        metrics['accuracy']=[.75,.25][len(seen)-1]
        return metrics
    monkeypatch.setattr(ValidationEvaluator,'evaluate',controlled)
    initial,_=task.starting_model()
    root=runner.run(task,tmp_path/'adam',algorithm='adam',parameters=['classifier.bias'],
        algorithm_config={'steps':2,'learning_rate':.01},training_data='diagnostic',device='cuda:0',batch_size=2,eval_every=1)
    best,_=load_checkpoint(root/'best');last,_=load_checkpoint(root/'last');final,_=load_checkpoint(root/'model')
    assert torch.equal(best.classifier.bias,seen[0]);assert torch.equal(last.classifier.bias,seen[1])
    assert torch.equal(final.classifier.bias,best.classifier.bias)
    assert not torch.equal(best.classifier.bias,last.classifier.bias)
    for name,value in initial.named_parameters():
        if name!='classifier.bias':assert torch.equal(value,dict(last.named_parameters())[name])
    assert read_json(root/'summary.json')['best']['step']==1


def test_finetune_trainer_exports_last_without_selecting_start(data_root,tmp_path,tiny_model):
    from transformers import ViTModel
    from cifar100.finetune import finetune
    model,processor=tiny_model
    raw=tmp_path/'pretrained'
    ViTModel(model.config).save_pretrained(raw);processor.save_pretrained(raw)
    root=finetune(data_root,tmp_path/'finetune',pretrained=raw,training_args={
        'max_steps':1,'per_device_train_batch_size':2,'per_device_eval_batch_size':2,
        'eval_strategy':'steps','eval_steps':1,'save_strategy':'steps','save_steps':1,
        'disable_tqdm':True,'use_cpu':True})
    saved,_=load_checkpoint(root/'last')
    assert saved.config.num_labels==100
    assert read_json(root/'summary.json')['global_step']==1
    assert (root/'trainer/checkpoint-1/optimizer.pt').is_file()
    assert read_json(root/'summary.json')['starting_point_selection']=='deferred_to_experimenter'
