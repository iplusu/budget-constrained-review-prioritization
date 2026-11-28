"""L1-R1: synthetic guard-only SIGKILL regression, not neural recovery qualification."""
import json
import signal
import subprocess
import sys

import pytest

from ecr import cli
from ecr.models import checkpoints as CP, deberta
from test_analysis_provenance import synthetic_out


def test_L1_R1_sigkill_preserves_binding_and_allows_approved_resume(synthetic_out, monkeypatch):
    P = synthetic_out
    for name in ('ECR_ATTEMPT_ID', 'ECR_APPROVED_ATTEMPTS', 'ECR_CHECKPOINT_BACKUP_ROOT'):
        monkeypatch.delenv(name, raising=False)
    argv = ['--out', str(P.out), 'train', '--dataset', P.ds, '--split', P.sp,
            '--seed', '42', '--model', 'B2', '--device', 'cpu']
    # The real CLI persists the attempt; only the fit is replaced with a guard-only journal.
    child = subprocess.run([sys.executable, '-c', '''
import os, signal, sys
from ecr import cli
from ecr.models import checkpoints as CP

def killed_fit(a, P, d, rec):
    deps = {'scope': 'synthetic guard-only journal, NOT trained neural weights',
            'score_dependencies_sha256': rec['config_hash']}
    CP.publish(P.split / 'checkpoints' / rec['run_id'], 'last', deps,
               lambda p: CP.atomic_json(p / 'state.json', {'scope': deps['scope']}), 'state.json')
    os.kill(os.getpid(), signal.SIGKILL)

cli._fit = killed_fit
cli.main(sys.argv[1:])
''', *argv], capture_output=True, text=True, timeout=60)
    assert child.returncode == -signal.SIGKILL == -9, child.stdout + child.stderr
    rid = cli.main_run('B2', 42)
    prev = cli.latest_run(P, rid)
    assert prev['status'] == 'started' and prev['attempt_id']
    binding = cli._digest(cli.score_dependencies(P, cli.Data(P), rid))
    last = P.split / 'checkpoints' / rid / 'last.json'
    deps = {'scope': 'synthetic guard-only journal, NOT trained neural weights',
            'score_dependencies_sha256': binding}
    CP.verify(last, deps)  # Independently recomputed dependencies, not the journal's own claims.
    CP.prepare(last.parent, deps, resume=True)
    before = last.read_bytes()
    print(json.dumps({'returncode': child.returncode, 'status': prev['status'],
                      'config_hash': prev['config_hash'], 'recomputed_binding': binding}))
    assert prev['config_hash'] and prev['config_hash'] == binding

    # Resume traverses the real _fit up to the neural boundary; no Torch or weights needed.
    def reached_fit(*args, checkpoint_dir, dependencies, resume, **kwargs):
        assert resume and checkpoint_dir == last.parent
        assert dependencies['score_dependencies_sha256'] == binding
        CP.prepare(checkpoint_dir, deps, resume=resume)
        raise InterruptedError('approved resume reached fit logic')

    monkeypatch.setattr(deberta, 'fit_and_encode', reached_fit)
    with pytest.raises(InterruptedError, match='approved resume reached fit logic'):
        cli.main([*argv, '--resume', '--retry-attempt', prev['attempt_id']])
    resumed = cli.latest_run(P, rid)
    assert resumed['retry_of'] == prev['attempt_id']
    assert resumed['attempt_id'] != prev['attempt_id']
    assert 'dependencies differ' not in resumed['failure_reason']
    assert last.read_bytes() == before and not (last.parent / 'selected.json').exists()
