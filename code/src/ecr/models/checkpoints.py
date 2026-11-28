"""Native model bundles and epoch journals. JSON manifests commit immutable files last.

Only load our verified, dependency-bound artifacts; never pickle sklearn objects.
Torch readers always use weights_only=True. Hashes detect corruption, not malicious
replacement of a trusted manifest: callers must supply independently known dependencies.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np

from .. import config as C
from ..features import array_hash


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def digest(value):
    """Content, dtype and shape, including text/ordered graph dictionaries; no object pointers."""
    if isinstance(value, np.ndarray) and value.dtype.kind not in 'OUS':
        return array_hash(value)
    if isinstance(value, dict):
        value = [(str(k), digest(v)) for k, v in value.items()]
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def dependencies(family, inputs, y, train_idx, val_idx, seed, setting, extra=None):
    versions = {}
    for name in ('numpy', 'scikit-learn', 'lightgbm', 'torch', 'torch-geometric', 'transformers'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    files = [*Path(__file__).parent.glob('*.py'), Path(C.__file__),
             Path(__file__).parents[1] / 'features.py', Path(__file__).parents[1] / 'graph.py',
             Path(__file__).parents[1] / 'evaluation.py']
    return jsonable(dict(family=family, inputs=digest(inputs), train=digest(np.asarray(train_idx)),
        validation=digest(np.asarray(val_idx)), train_labels=digest(np.asarray(y)[train_idx]),
        validation_labels=digest(np.asarray(y)[val_idx]), seed=int(seed), setting=setting,
        training=C.TRAINING, versions=versions, source={p.name: C.file_sha256(p) for p in files},
        caller=extra or {}))


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    try:
        with tmp.open('x') as f:
            json.dump(jsonable(value), f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink()


def verify(manifest, expected_dependencies):
    """Verify every file before a native loader sees any bytes. No path escapes/symlinks."""
    if not isinstance(expected_dependencies, dict) or not expected_dependencies:
        raise ValueError('independent checkpoint dependencies required')
    manifest = Path(manifest)
    if manifest.is_symlink():
        raise ValueError('checkpoint manifest symlink rejected')
    meta = json.loads(manifest.read_text())
    if meta.get('format') != 1 or meta.get('dependencies') != jsonable(expected_dependencies):
        raise RuntimeError('checkpoint dependencies differ (different configuration)')
    if not meta.get('files') or meta.get('primary') not in meta['files']:
        raise ValueError('incomplete checkpoint manifest')
    paths = {}
    for name, checksum in meta['files'].items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('checkpoint path escapes bundle')
        p = manifest.parent / rel
        if any(q.is_symlink() for q in (p, *p.parents)) or not p.is_file():
            raise ValueError('checkpoint file absent or symlink')
        if C.file_sha256(p) != checksum:
            raise ValueError('checkpoint hash mismatch')
        paths[name] = p
    return meta, paths


def prepare(directory, deps, resume=False):
    if directory is None:
        if resume:
            raise ValueError('resume requires checkpoint_dir')
        return
    p = Path(directory)
    for name in ('selected.json', 'last.json'):
        if (p / name).exists():
            verify(p / name, deps)
            if name == 'selected.json' or not resume:
                raise FileExistsError('checkpoint exists; completed fits are never overwritten; resume must be explicit')
    if resume and not (p / 'last.json').exists():
        raise FileNotFoundError('resume checkpoint missing')


def publish(directory, tag, deps, writer, primary, metadata=None):
    """A crash before manifest replacement leaves the previous generation readable."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / (tag + '.json')
    if manifest.exists():
        verify(manifest, deps)
        if tag == 'selected':
            raise FileExistsError('selected checkpoint is immutable')
    generation = directory / (tag + '-' + uuid.uuid4().hex)
    generation.mkdir()
    writer(generation)
    files = {}
    for p in sorted(generation.rglob('*')):
        if p.is_symlink():
            raise ValueError('checkpoint file symlink rejected')
        if p.is_file():
            with p.open('rb') as f:
                os.fsync(f.fileno())
            files[str(p.relative_to(directory))] = C.file_sha256(p)
    for p in sorted([generation, *[q for q in generation.rglob('*') if q.is_dir()]], reverse=True):
        fsync_dir(p)
    meta = dict(format=1, dependencies=deps, files=files,
                primary=str((generation / primary).relative_to(directory)), metadata=metadata or {})
    if meta['primary'] not in files:
        raise ValueError('incomplete checkpoint bundle; previous manifest preserved')
    atomic_json(manifest, meta)
    verify(manifest, deps)
    return dict(checkpoint=str(generation / primary), checkpoint_manifest=str(manifest), checkpoint_dependencies=deps)


def copy_bundle(manifest, destination, expected_dependencies):
    """Synchronous CPU copy/restore. Publish the destination manifest only after hash+fsync.

    Suitable for an existing NFS backup root; callers decide that root. No GPU or
    background process is kept alive between fits. A copy failure is a failed epoch.
    """
    manifest, destination = Path(manifest), Path(destination)
    meta, paths = verify(manifest, expected_dependencies)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / manifest.name
    if target.exists():
        old, _ = verify(target, expected_dependencies)
        if manifest.name == 'selected.json' and old != meta:
            raise FileExistsError('backup selected checkpoint is immutable')
    for name, source in paths.items():
        dst = destination / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if C.file_sha256(dst) != meta['files'][name]:
                raise ValueError('existing backup file hash mismatch')
            continue
        tmp = dst.with_name('.' + dst.name + '.' + uuid.uuid4().hex)
        try:
            shutil.copyfile(source, tmp)
            with tmp.open('rb') as f:
                os.fsync(f.fileno())
            if C.file_sha256(tmp) != meta['files'][name]:
                raise ValueError('backup copy hash mismatch')
            os.replace(tmp, dst)
            fsync_dir(dst.parent)
        finally:
            if tmp.exists():
                tmp.unlink()
    atomic_json(target, meta)
    verify(target, expected_dependencies)
    return str(target)


def load_torch(manifest, expected_dependencies):
    import torch
    meta, files = verify(manifest, expected_dependencies)
    # Recheck the actual open bytes: verification and deserialization share this buffer.
    import io
    raw = files[meta['primary']].read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta['files'][meta['primary']]:
        raise ValueError('checkpoint hash changed during load')
    return torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)


def rng_state(generator=None):
    import random
    import torch
    ns = np.random.get_state()
    private = None
    if isinstance(generator, torch.Generator):
        private = generator.get_state()
    elif isinstance(generator, np.random.Generator):
        private = generator.bit_generator.state
    return dict(python=random.getstate(), numpy=(ns[0], ns[1].tolist(), *ns[2:]),
                torch=torch.get_rng_state(), private=private,
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state, generator=None):
    import random
    import torch
    random.setstate(state['python'])
    ns = state['numpy']
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])
    if isinstance(generator, torch.Generator):
        generator.set_state(state['private'])
    elif isinstance(generator, np.random.Generator):
        generator.bit_generator.state = state['private']
