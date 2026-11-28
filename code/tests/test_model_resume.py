"""Synthetic CPU-only real torch fits; no model downloads or GPU qualification."""
import json
from pathlib import Path

import numpy as np
import pytest

from ecr import config as C, features as F, graph as G
from ecr.models import checkpoints as CP, mlp


def assert_same(a, b):
    import torch
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_same(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert a == b


def interrupt(ep, manifest):
    if ep == 2:
        raise InterruptedError('synthetic interruption after durable epoch')


@pytest.mark.parametrize('family', ['D0', 'B4a', 'B5', 'G1', 'G2'])
@pytest.mark.parametrize('level', ['CFULL', 'C0'])
def test_real_cpu_resume_and_selected_roundtrip(tmp_path, monkeypatch, registry, family, level):
    torch = pytest.importorskip('torch')
    pytest.importorskip('torch_geometric')
    from ecr.models import graphsage, hgt
    assert not torch.cuda.is_initialized()
    monkeypatch.setitem(C.TRAINING, 'mlp', {**C.TRAINING['mlp'], 'max_epochs': 4, 'patience': 4})
    monkeypatch.setitem(C.TRAINING, 'gnn', {**C.TRAINING['gnn'], 'max_epochs': 4, 'patience': 4})
    # Tiny batching exercises the private shuffle generator multiple times/epoch.
    monkeypatch.setattr(mlp, 'MLP_BATCH', 7)
    f = F.context_frame(registry.iloc[:40])
    codes = F.Codes.from_frame(f)
    masks = {k: np.full(len(f), level == 'CFULL', bool) for k in F.ENTITY_COLS}
    T = np.random.default_rng(6).normal(size=(len(f), 8)).astype(np.float32)
    bundle = F.raw_bundle(T, F.build_R(f), F.build_A(f, masks), F.build_P(f, T, masks))
    y = np.arange(len(f)) % 2
    tr, va = np.arange(24), np.arange(24, 32)
    st = dict(hidden=8, dropout=0.2, lr=0.003, weight_decay=0.001)
    if family.startswith('G'):
        x, prep = mlp.mlp_design('B4a', bundle, tr, return_state=True)
        arrays = G.build_graph_arrays(f, codes, x, masks)
        arrays['preprocessing'] = prep
        fn = graphsage.fit_g1 if family == 'G1' else hgt.fit
        def fit(path, **kw):
            return fn(arrays, y, tr, va, 42, st, 'cpu', checkpoint_dir=path, **kw)
    else:
        def fit(path, **kw):
            return mlp.fit(family, bundle, y, tr, va, 42, st, 'cpu', checkpoint_dir=path, **kw)
    whole = fit(tmp_path / 'whole')
    backup = tmp_path / 'durable'
    with pytest.raises(InterruptedError):
        fit(tmp_path / 'interrupted', backup_dir=backup, on_epoch=interrupt)
    deps = whole['checkpoint_dependencies']
    last = tmp_path / 'interrupted' / 'last.json'
    saved = CP.load_torch(last, deps)
    assert saved['epoch'] == 2 and len(saved['history']) == 2
    assert set(('model', 'optimizer', 'scheduler', 'scaler', 'rng', 'best_state', 'metadata')) <= saved.keys()
    assert_same(saved, CP.load_torch(backup / 'last.json', deps))
    before_partial = {str(p): p.read_bytes() for p in (tmp_path / 'interrupted').rglob('*') if p.is_file()}
    y[0] = 1 - y[0]
    with pytest.raises(RuntimeError, match='dependencies'):
        fit(tmp_path / 'interrupted', resume=True)
    assert before_partial == {str(p): p.read_bytes() for p in (tmp_path / 'interrupted').rglob('*') if p.is_file()}
    y[0] = 1 - y[0]
    # Restore to a new work directory, without relying on any original files.
    CP.copy_bundle(backup / 'last.json', tmp_path / 'restored', deps)
    resumed = fit(tmp_path / 'restored', resume=True)
    np.testing.assert_array_equal(whole['scores'], resumed['scores'])
    assert whole['best_epoch'] == resumed['best_epoch']
    for left, right in zip(whole['history'], resumed['history']):
        for key in ('epoch', 'loss', 'val_AP'):
            assert left[key] == right[key]
    wl = CP.load_torch(tmp_path / 'whole' / 'last.json', deps)
    rl = CP.load_torch(tmp_path / 'restored' / 'last.json', deps)
    for key in ('model', 'optimizer', 'scheduler', 'scaler', 'rng', 'best_state', 'epoch'):
        assert_same(wl[key], rl[key])
    if family.startswith('G'):
        selected = CP.load_torch(resumed['checkpoint_manifest'], deps)
        # Rebuild real graph inputs using the SAVED fitted preprocessing, not refitted statistics.
        reloaded_x = mlp.mlp_design('B4a', bundle, state=selected['metadata']['preprocessing'])
        replay_arrays = G.build_graph_arrays(f, codes, reloaded_x, masks)
        replay = graphsage.predict_saved(resumed['checkpoint_manifest'], replay_arrays, deps, device='cpu')
        assert resumed['inactive_params_epoch1'] == whole['inactive_params_epoch1']
        if level == 'C0':
            assert any('convs' in n for n in resumed['inactive_params_epoch1'])
        if family == 'G1':
            assert resumed['width_match']['g1_params'] == resumed['trainable_params']
    else:
        replay = mlp.predict_saved(resumed['checkpoint_manifest'], bundle, deps, device='cpu')
    np.testing.assert_array_equal(replay, whole['scores'])
    before = {str(p): p.read_bytes() for p in (tmp_path / 'restored').rglob('*') if p.is_file()}
    with pytest.raises((ValueError, RuntimeError, FileExistsError)):
        fit(tmp_path / 'restored', resume=True, dependencies={'changed': True})
    assert before == {str(p): p.read_bytes() for p in (tmp_path / 'restored').rglob('*') if p.is_file()}
    assert not torch.cuda.is_initialized()


def test_deberta_real_tiny_cpu_loop_resume(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification
    from ecr.models import deberta
    cfg = {**C.TRAINING['deberta'], 'epochs': 4, 'lr': 0.001}
    ids = [[1, 2 + i % 6, 3, 4] + ([5] if i % 2 else []) for i in range(40)]
    y = np.arange(len(ids)) % 2
    tr, va = np.arange(24), np.arange(24, 32)

    def fit(path, **kw):
        mlp.seed_everything(42)
        model = DebertaV2ForSequenceClassification(DebertaV2Config(vocab_size=20, hidden_size=8,
            intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=32,
            hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2, num_labels=2))
        return deberta.fit_tokenized(model, ids, y, tr, va, 42, cfg, 'cpu', 0,
                                    checkpoint_dir=path, **kw)
    whole = fit(tmp_path / 'whole')
    with pytest.raises(InterruptedError):
        fit(tmp_path / 'part', on_epoch=interrupt, backup_dir=tmp_path / 'backup')
    deps = whole['checkpoint_dependencies']
    CP.copy_bundle(tmp_path / 'backup/last.json', tmp_path / 'restore', deps)
    resumed = fit(tmp_path / 'restore', resume=True)
    np.testing.assert_array_equal(whole['scores'], resumed['scores'])
    np.testing.assert_array_equal(whole['scores'], deberta.predict_saved(
        resumed['checkpoint_manifest'], ids, deps, device='cpu'))
    state = CP.load_torch(resumed['checkpoint_manifest'], deps)
    selected = DebertaV2ForSequenceClassification(DebertaV2Config(**state['metadata']['model_config']))
    selected.load_state_dict(state['model'])
    native = CP.publish(tmp_path / 'native', 'selected', deps,
        lambda p: selected.save_pretrained(p, safe_serialization=True), 'model.safetensors')
    np.testing.assert_array_equal(whole['scores'], deberta.predict_saved(
        native['checkpoint_manifest'], ids, deps, device='cpu'))
    for key in ('model', 'optimizer', 'scheduler', 'scaler', 'rng', 'best_state', 'epoch'):
        assert_same(CP.load_torch(tmp_path / 'whole/last.json', deps)[key],
                    CP.load_torch(tmp_path / 'restore/last.json', deps)[key])
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('family', ['B5', 'G1', 'G2'])
def test_cli_torch_returns_real_checkpoint_and_metadata(tmp_path, monkeypatch, registry, family):
    torch = pytest.importorskip('torch')
    pytest.importorskip('torch_geometric')
    from ecr import cli
    from types import SimpleNamespace
    monkeypatch.setitem(C.TRAINING, 'mlp', {**C.TRAINING['mlp'], 'max_epochs': 2, 'patience': 2})
    monkeypatch.setitem(C.TRAINING, 'gnn', {**C.TRAINING['gnn'], 'max_epochs': 2, 'patience': 2})
    f = F.context_frame(registry.iloc[:40])
    d = SimpleNamespace(frame=f, codes=F.Codes.from_frame(f), y=np.arange(len(f)) % 2,
                        idx={'train': np.arange(24), 'validation': np.arange(24, 32)})
    masks = {k: np.zeros(len(f), bool) for k in F.ENTITY_COLS}
    T = np.random.default_rng(2).normal(size=(len(f), 8)).astype(np.float32)
    b = F.raw_bundle(T, F.build_R(f), F.build_A(f, masks), F.build_P(f, T, masks))
    a = SimpleNamespace(seed=42, device='cpu', representation='RC-LOO', pathway='full', tune=False)
    st = dict(hidden=8, dropout=0.2, lr=0.003, weight_decay=0.001)
    scores, meta, _, _ = cli._fit_torch(a, d, family, b, masks, [st], {}, checkpoint_dir=tmp_path)
    assert isinstance(meta['checkpoint'], str) and Path(meta['checkpoint']).is_file()
    assert len(meta['history']) == 2 and meta['timings_s']['inference'] >= 0
    saved = CP.load_torch(meta['checkpoint_manifest'], meta['checkpoint_dependencies'])
    assert saved['metadata']['preprocessing']
    if family.startswith('G'):
        assert meta['inactive_params_epoch1'] and meta['hidden'] > 0
        if family == 'G1':
            assert meta['width_match']['g1_params'] == meta['trainable_params']
    else:
        assert meta['input_dim'] > 0
    assert np.isfinite(scores).all()
    assert not torch.cuda.is_initialized()


def test_earliest_best_is_separate_from_last_and_patience_survives_resume(tmp_path):
    torch = pytest.importorskip('torch')
    deps = {'scope': 'synthetic real AdamW AP-tie fixture'}
    x, y = torch.tensor([[-1.0], [1.0]]), torch.tensor([0.0, 1.0])
    def fit(path, **kw):
        mlp.seed_everything(42)
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.5)
        opt = torch.optim.AdamW(model.parameters(), lr=0.05)
        def train(ep):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).ravel(), y)
            loss.backward()
            opt.step()
            return loss.detach().item()
        def predict():
            with torch.no_grad():
                return model(x).ravel().numpy()
        return mlp.early_stopping_fit(model, train, predict, y.numpy(), np.arange(2), 8, 2,
            optimizer=opt, checkpoint_dir=path, dependencies=deps, **kw)
    whole = fit(tmp_path / 'whole')
    def stop(ep, manifest):
        if ep == 3:
            raise InterruptedError('synthetic interruption at early-stop boundary')
    with pytest.raises(InterruptedError):
        fit(tmp_path / 'part', on_epoch=stop)
    resumed = fit(tmp_path / 'part', resume=True)
    assert len(resumed['history']) == 3 and resumed['best_epoch'] == 1
    np.testing.assert_array_equal(resumed['scores'], whole['scores'])
    last = CP.load_torch(tmp_path / 'part/last.json', deps)
    best = CP.load_torch(resumed['checkpoint_manifest'], deps)
    assert last['epoch'] == 3 and not torch.equal(last['model']['weight'], best['model']['weight'])
    assert_same(last['best_state'], best['model'])
    Path(resumed['checkpoint']).write_bytes(b'untrusted replacement')
    with pytest.raises(ValueError, match='hash'):
        CP.load_torch(resumed['checkpoint_manifest'], deps)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('family', ['G1', 'G2'])
def test_cli_full_placement_at_real_forward_tensor_boundary(tmp_path, monkeypatch, registry, family):
    torch = pytest.importorskip('torch')
    pytest.importorskip('torch_geometric')
    from types import SimpleNamespace
    from ecr import cli
    from ecr.models import graphsage
    monkeypatch.setitem(C.TRAINING, 'gnn', {**C.TRAINING['gnn'], 'max_epochs': 1, 'patience': 1})
    frame = F.context_frame(registry.iloc[:40])
    frame.loc[0, 'user_id'], frame.loc[0, 'rating'] = 'synthetic_singleton', np.nan
    codes = F.Codes.from_frame(frame)
    masks = {k: np.ones(len(frame), bool) for k in F.ENTITY_COLS}
    T = np.random.default_rng(7).normal(size=(len(frame), 8)).astype(np.float32)
    tr, va = np.arange(24), np.arange(24, 32)
    d = SimpleNamespace(frame=frame, codes=codes, y=np.arange(len(frame)) % 2,
                        idx={'train': tr, 'validation': va})
    inputs = {}
    factory = graphsage.make_graph_net
    def capture(*args, **kwargs):
        model = factory(*args, **kwargs)
        def before_forward(model, args):
            if a.representation not in inputs:
                inputs[a.representation] = {k: v.detach().clone() for k, v in args[0].items()}
        model.register_forward_pre_hook(before_forward)
        return model
    monkeypatch.setattr(graphsage, 'make_graph_net', capture)
    for rep in ('SH-Full', 'RC-Full'):
        b = F.raw_bundle(T, F.build_R(frame), G.review_A(frame, codes, masks, rep), None)
        a = SimpleNamespace(seed=42, device='cpu', representation=rep, pathway='full', tune=False)
        _, meta, _, _ = cli._fit_torch(a, d, family, b, masks,
            [dict(hidden=8, dropout=0.2, lr=0.003, weight_decay=0.001)], {}, checkpoint_dir=tmp_path / rep)
        assert all(meta['representation_checks'].values())
    sh, rc = inputs['SH-Full'], inputs['RC-Full']
    assert torch.equal(sh['user'][codes.author], rc['review'][:, -14:-7])
    assert torch.equal(sh['business'][codes.business], rc['review'][:, -7:])
    assert torch.equal(sh['review'][:, :-14], rc['review'][:, :-14])
    assert not sh['review'][:, -14:].any() and not rc['user'].any() and not rc['business'].any()
    assert not torch.cuda.is_initialized()
