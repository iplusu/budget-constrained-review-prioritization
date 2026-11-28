"""L1-L7 regression fixtures: synthetic CPU only, no production recovery qualification."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecr import cli, lane, reporting
from ecr.models import baselines, checkpoints as CP, deberta
from test_analysis_provenance import synthetic_out, train_b0
from test_analysis_completeness import contrast_rows
from test_lane_recovery import setup_lane, command


def train(P, model, *args):
    cli.main(['--out', str(P.out), 'train', '--dataset', P.ds, '--split', P.sp,
              '--seed', '42', '--model', model, '--device', 'cpu', *args])


@pytest.mark.parametrize('flags', [['--resume'], ['--checkpoint-backup', '/synthetic/backup']])
def test_L1_explicit_cli_options(flags):
    a = cli.build_parser().parse_args(['train', '--dataset', 'yelpnyc', '--seed', '42', '--model', 'G2', *flags])
    assert a.resume if '--resume' in flags else a.checkpoint_backup == Path('/synthetic/backup')


@pytest.mark.parametrize('model,tune', [('B0', False), ('B1', False), ('B3', False), ('B4b', False),
                                       ('B6', False), ('B5', True), ('G1', True), ('G2', True), ('D0', True)])
def test_L1_unsupported_resume_never_fits(synthetic_out, monkeypatch, model, tune):
    def unexpected(*args):
        pytest.fail('unsupported resume reached fit')
    monkeypatch.setattr(cli, '_fit', unexpected)
    with pytest.raises(ValueError, match='single-setting neural'):
        train(synthetic_out, model, '--resume', *(['--tune'] if tune else []))


def test_L1_resume_approval_and_dependencies(synthetic_out, monkeypatch):
    P = synthetic_out
    def interrupted(*args):
        raise InterruptedError('synthetic pre-fit interruption')
    monkeypatch.setattr(cli, '_fit', interrupted)
    with pytest.raises(RuntimeError, match='approval'):
        train(P, 'B2', '--resume', '--retry-attempt', 'nonexistent')
    with pytest.raises(InterruptedError):
        train(P, 'B2')
    prev = cli.latest_run(P, cli.main_run('B2', 42))
    def unexpected(*args):
        pytest.fail('unapproved or stale resume reached fit')
    monkeypatch.setattr(cli, '_fit', unexpected)
    for approval in ([], ['--retry-attempt', 'wrong']):
        with pytest.raises(RuntimeError, match='approval'):
            train(P, 'B2', '--resume', *approval)
    p = P.plan / 'analysis_plan.json'
    p.write_text(p.read_text() + '\n')
    with pytest.raises(RuntimeError, match='resume dependencies'):
        train(P, 'B2', '--resume', '--retry-attempt', prev['attempt_id'])


def test_L1_real_tiny_deberta_cli_epoch_resume(synthetic_out, monkeypatch):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    P = synthetic_out
    assert not torch.cuda.is_initialized()
    # Existing tiny-DeBERTa fixture approach: random local weights, no hub access.
    class Tokenizer:
        pad_token_id = 0
        def __call__(self, texts, **kwargs):
            return {'input_ids': [[1, 2 + i % 6, 3, 4] for i in range(len(texts))]}
        def get_vocab(self):
            return {str(i): i for i in range(20)}
        def save_pretrained(self, path):
            (path / 'synthetic_tokenizer.json').write_text(json.dumps(self.get_vocab()))
    monkeypatch.setattr(transformers.DebertaV2Tokenizer, 'from_pretrained', lambda *a, **k: Tokenizer())
    def local_model(*args, **kwargs):
        return transformers.DebertaV2ForSequenceClassification(transformers.DebertaV2Config(
            vocab_size=20, hidden_size=cli.C.ENCODER['dim'], intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=32,
            num_labels=2, hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2))
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, 'from_pretrained', local_model)
    native_fit = deberta.fit_tokenized
    def stop(ep, manifest):
        if ep == 2:
            raise InterruptedError('synthetic durable epoch interruption')
    def fit(*args, **kwargs):
        return native_fit(*args, **{**kwargs, 'on_epoch': stop})
    monkeypatch.setattr(deberta, 'fit_tokenized', fit)
    backup = P.out / 'epoch_backup'
    with pytest.raises(InterruptedError):
        train(P, 'B2', '--checkpoint-backup', str(backup))
    rid = cli.main_run('B2', 42)
    prev = cli.latest_run(P, rid)
    last = P.split / 'checkpoints' / rid / 'last.json'
    deps = json.loads(last.read_text())['dependencies']
    copied = backup / P.ds / P.sp / 'checkpoints' / rid / 'last.json'
    assert CP.load_torch(copied, deps)['epoch'] == 2
    before = last.read_bytes()
    # Approval alone must never silently resume or overwrite the epoch journal.
    with pytest.raises(FileExistsError, match='resume must be explicit'):
        train(P, 'B2', '--retry-attempt', prev['attempt_id'])
    assert last.read_bytes() == before
    prev = cli.latest_run(P, rid)
    monkeypatch.setattr(deberta, 'fit_tokenized', native_fit)
    train(P, 'B2', '--resume', '--retry-attempt', prev['attempt_id'], '--checkpoint-backup', str(backup))
    completed = cli.latest_run(P, rid)
    scores = cli._load_scores(P, rid)
    assert completed['status'] == 'completed' and completed['retry_of'] == prev['attempt_id']
    assert CP.load_torch(last, deps)['epoch'] == 3
    native = Path(completed['checkpoint_manifest'])
    np.testing.assert_array_equal(scores.raw_score.to_numpy(), deberta.predict_saved(
        native, Tokenizer()(cli.Data(P).frame.text)['input_ids'], deps, device='cpu'))
    assert CP.verify(copied.parent / 'pretrained/selected.json', deps)[0] == CP.verify(native, deps)[0]
    # Finalization recovery remains explicitly unsupported, even with a valid last journal.
    with pytest.raises(FileExistsError, match='completed fits'):
        CP.prepare(last.parent, deps, resume=True)
    # L3: native HF auxiliary members must also invalidate the shared score consumer.
    config = Path(completed['checkpoint']).parent / 'config.json'
    config.write_text(config.read_text() + ' ')
    with pytest.raises(ValueError, match='checkpoint hash'):
        cli._load_scores(P, rid)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mutation', ['replacement_T', 'manifest_only'])
def test_L2_original_T_producer_binding(synthetic_out, monkeypatch, mutation):
    P = synthetic_out
    def encode(texts, y, tr, va, seed, setting, device, *, checkpoint_dir, dependencies, **kw):
        # Explicit synthetic encoder output, not a downloaded/pretrained model.
        T = np.zeros((len(texts), cli.C.ENCODER['dim']), np.float32)
        def save(p):
            np.save(p / 'fixture.npy', T)
            (p / 'config.json').write_text(json.dumps({'scope': 'synthetic CPU encoder fixture'}))
        bundle = CP.publish(checkpoint_dir, 'selected', dependencies, save, 'fixture.npy')
        return dict(T=T, scores=baselines.b0_scores(len(y), seed), best_epoch=1, history=[], timings_s={}, **bundle)
    monkeypatch.setattr(deberta, 'fit_and_encode', encode)
    train(P, 'B2')
    rid = cli.main_run('B2', 42)
    d = cli.Data(P)
    assert cli._load_scores(P, rid, d) is not None
    # Replace BOTH cache and self-checksum; original producer and checkpoint are untouched.
    tp, mp = P.seed(42) / 'T.npy', P.seed(42) / 'T_manifest.json'
    man = json.loads(mp.read_text())
    if mutation == 'replacement_T':
        changed = np.ones_like(np.load(tp))
        np.save(tp, changed)
        man['T_sha256'] = cli.F.array_hash(changed)
    else:
        man['producer']['attempt_id'] = 'replacement-producer'
    mp.write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match='T.*producer|T.*manifest|T.*checkpoint'):
        cli._load_scores(P, rid, d)
    cli.main(['--out', str(P.out), 'retention', '--dataset', P.ds])
    def unexpected(*a, **kw):
        pytest.fail('replacement T reached downstream fit')
    monkeypatch.setattr(cli, '_fit', unexpected)
    with pytest.raises(RuntimeError, match='T.*producer|T.*manifest|T.*checkpoint'):
        train(P, 'B5', '--tune')


def test_L3_auxiliary_native_bundle_member(synthetic_out):
    P = synthetic_out
    train(P, 'B1', '--tune')
    rid = cli.run_id('B1', 'tuning')
    scores = cli._load_scores(P, rid)
    rec = cli.latest_run(P, rid)
    meta = json.loads(Path(rec['checkpoint_manifest']).read_text())
    np.testing.assert_array_equal(scores.raw_score, baselines.predict_saved(
        rec['checkpoint_manifest'], cli.Data(P).frame.text.to_numpy(), meta['dependencies']))
    extra = Path(rec['checkpoint']).parent / 'preprocessing.json'
    extra.write_text(extra.read_text() + ' ')
    with pytest.raises((RuntimeError, ValueError), match='checkpoint.*hash|checkpoint.*content'):
        cli._load_scores(P, rid)


def test_L4_plan_preserves_model_manifest_bytes(synthetic_out):
    P = synthetic_out
    mp = P.plan / 'model_manifest.json'
    spec = json.loads(mp.read_text())
    mp.write_text(json.dumps(spec, sort_keys=True, separators=(',', ':')) + '\n')
    before = mp.read_bytes()
    train_b0(P)
    cli.main(['--out', str(P.out), 'plan'])
    assert mp.read_bytes() == before
    assert cli._load_scores(P, cli.main_run('B0', 42)) is not None
    spec['training']['checkpoint_rule'] = 'unregistered'
    mp.write_text(json.dumps(spec))
    bad = mp.read_bytes()
    with pytest.raises(RuntimeError, match='model_manifest.*frozen'):
        cli.main(['--out', str(P.out), 'plan'])
    assert mp.read_bytes() == bad


@pytest.mark.parametrize('kind', ['unregistered', 'different_registered'])
def test_L5_final_setting_preflight(synthetic_out, monkeypatch, kind):
    P = synthetic_out
    train(P, 'B1', '--tune')
    fp = cli._frozen_settings_path(P)
    frozen = json.loads(fp.read_text())
    original = frozen['B1']
    frozen['B1'] = ({**original, 'C': 123.0} if kind == 'unregistered' else
                    next(s for s in cli._settings('B1') if s != original))
    fp.write_text(json.dumps(frozen))
    def unexpected(*a, **kw):
        pytest.fail('incorrect frozen setting reached fit')
    monkeypatch.setattr(cli, '_fit', unexpected)
    with pytest.raises(RuntimeError, match='registered|selected.*tuning|tuning.*selected'):
        train(P, 'B1')


def test_L1_lane_epoch_backup_is_separate_from_score_backup(tmp_path, monkeypatch):
    P = setup_lane(tmp_path)
    monkeypatch.setattr(lane, 'pending_commands', lambda _: [command('B1', True)])
    monkeypatch.setattr(lane.shutil, 'which', lambda _: None)
    epoch_backup, score_backup = tmp_path / 'epochs', tmp_path / 'scores'
    lane.run_lane(P, score_backup, checkpoint_backup=epoch_backup)
    rid = cli.run_id('B1', 'tuning')
    rec = cli.latest_run(P, rid)
    deps = json.loads(Path(rec['checkpoint_manifest']).read_text())['dependencies']
    assert CP.verify(epoch_backup / P.ds / P.sp / 'checkpoints' / rid / 'selected.json', deps)
    state = json.loads((P.out / 'registered_nyc_S0_seed42_main/queue_status.json').read_text())
    saved = lane.verify_backup(Path(state['backup_snapshot']))
    assert 'no epoch resume' in saved['scope']
    assert not any('checkpoints/' in name for name in saved['files'])


def test_L5_lane_rejects_wrong_selected_setting_before_spawn(tmp_path, monkeypatch):
    P = setup_lane(tmp_path)
    train(P, 'B1', '--tune')
    fp = cli._frozen_settings_path(P)
    frozen = json.loads(fp.read_text())
    frozen['B1'] = next(s for s in cli._settings('B1') if s != frozen['B1'])
    fp.write_text(json.dumps(frozen))
    def unexpected(*a, **kw):
        pytest.fail('lane spawned a child before validating frozen settings')
    monkeypatch.setattr(lane.subprocess, 'Popen', unexpected)
    with pytest.raises(RuntimeError, match='selected.*tuning'):
        lane.run_lane(P, tmp_path / 'backup')


def test_L6_report_undefined_numeric_and_lossless_identity(tmp_path):
    c = contrast_rows().iloc[[0]].assign(contrast_id='GRAPH_G1_B5', metric='AP', budget='0.10',
                                        first='NA', comparator='001', invalid_reason='no positive test weight')
    for scheme in cli.C.BOOTSTRAP_SCHEMES:
        c[f'{scheme}_lo'] = c[f'{scheme}_hi'] = np.nan
        c[f'{scheme}_n_valid'] = 0
    c['mean_difference'] = np.nan
    p = tmp_path / 'yelpnyc/S0/resample/contrast_summary.csv'
    p.parent.mkdir(parents=True)
    c.to_csv(p, index=False)
    cli.main(['--out', str(tmp_path), 'report'])
    for name in ('cross_dataset_summary.csv', 'graph_value_assessment.csv'):
        got = pd.read_csv(tmp_path / 'report' / name, keep_default_na=False, dtype=str)
        assert len(got) == 1 and got.iloc[0]['first'] == 'NA' and got.iloc[0]['comparator'] == '001'
        assert got.iloc[0]['budget'] == '0.10' and got.iloc[0]['invalid_reason'] == 'no positive test weight'
        assert got.iloc[0]['support_reason']
        assert got.iloc[0]['user_lo'] == '' and got.iloc[0]['mean_difference'] == ''
        if name.startswith('graph'):
            assert got.iloc[0]['evidence'] == 'lacks_support'
            assert got.iloc[0]['support'] == 'support_limited'


def watch_sync(monkeypatch):
    events = []
    fsync, replace = os.fsync, os.replace
    def sync(fd):
        events.append(('sync', Path(os.readlink(f'/proc/self/fd/{fd}'))))
        return fsync(fd)
    def rename(src, dst):
        events.append(('replace', Path(dst)))
        return replace(src, dst)
    monkeypatch.setattr(os, 'fsync', sync)
    monkeypatch.setattr(os, 'replace', rename)
    return events


def assert_durable(events, target, boundary):
    i = events.index(('replace', target))
    assert any(kind == 'sync' and p.parent == target.parent and p.name.startswith('.' + target.name + '.')
               for kind, p in events[:i]), 'payload must sync before replacement'
    for parent in target.parents:
        assert ('sync', parent) in events[i + 1:boundary], f'unsynchronized ancestry: {parent}'


def test_L7_attempt_sync_before_real_child(tmp_path, monkeypatch):
    P = setup_lane(tmp_path)
    monkeypatch.setattr(lane, 'pending_commands', lambda _: [command()])
    monkeypatch.setattr(lane.shutil, 'which', lambda _: None)
    events = watch_sync(monkeypatch)
    popen = lane.subprocess.Popen
    def spawn(*args, **kwargs):
        lp = P.out / 'registered_nyc_S0_seed42_main'
        for name in ('child_attempts.csv', 'queue_status.json'):
            assert_durable(events, lp / name, len(events))
        return popen(*args, **kwargs)
    monkeypatch.setattr(lane.subprocess, 'Popen', spawn)
    lane.run_lane(P, tmp_path / 'backup')


def test_L7_backup_sync_before_registry_and_completion(tmp_path, monkeypatch):
    P = setup_lane(tmp_path)
    train_b0(P)
    events = watch_sync(monkeypatch)
    dst = lane.backup_snapshot(P, tmp_path / 'new/backup', 'attempt')
    registry_index = events.index(('replace', dst / 'run_registry.csv'))
    completion_index = events.index(('replace', dst / 'completion.json'))
    for name in lane.verify_backup(dst)['files']:
        p = dst / name
        assert_durable(events, p, completion_index if name == 'run_registry.csv' else registry_index)
    assert_durable(events, dst / 'completion.json', len(events))
