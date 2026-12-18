"""Immutable reference identities and a development-only file access boundary."""
import hashlib
import json
import os
from pathlib import Path
import sys
from .config import REPO, WORKSPACE, OUTPUT_ROOT, CONFIG_ROOT, STAGE1_ROOT
from synth_v1.stage1_artifacts import input_registry, check_identities, require


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')


def validate_output(path, new=True):
    p = Path(path).absolute()
    require(p.resolve().is_relative_to(OUTPUT_ROOT.absolute()) and p.resolve() != OUTPUT_ROOT.absolute(),
            'Stage-2 output must remain under its separate approved root')
    if new:
        require(not p.exists(), 'Refusing existing Stage-2 run directory')
    return p


def guard_checkpoint_path(path):
    p = Path(path).absolute()
    validate_output(p, new=True)


def source_hashes():
    paths = [*sorted((REPO/'synth_v1/stage2').glob('*.py')),
             *sorted((REPO/'tests').glob('test_v1_stage2_*.py')),
             *sorted(CONFIG_ROOT.glob('stage2_*.json')), REPO/'docs/V1_STAGE2_PROTOCOL.md']
    return {str(p): sha256(p) for p in paths}


def verify_identities():
    cfg_path = CONFIG_ROOT/'stage1_probe_audit.json'
    config = json.loads(cfg_path.read_text())
    registry = input_registry(config)
    provenance = json.loads((STAGE1_ROOT/'provenance.json').read_text())
    registry.update(provenance['stage1_source_hashes'])
    registry[str(cfg_path)] = provenance['config_sha256']
    artifact_map = json.loads((STAGE1_ROOT/'artifact_hashes.json').read_text())
    for name, digest in artifact_map.items():
        p = STAGE1_ROOT/name
        require(p.resolve().is_relative_to(STAGE1_ROOT.resolve()), 'Invalid Stage-1 artifact path')
        registry[str(p)] = digest
    locked = json.loads((CONFIG_ROOT/'stage2_inputs.json').read_text())
    for path, digest in locked.items():
        p = Path(path)
        require(p.resolve() == p.absolute(), 'Redirected protected input')
        require('final_test' not in str(p).lower() and p.is_relative_to(WORKSPACE), 'Forbidden input identity')
        registry[path] = digest
    # Exact overlap equality: an added lock cannot replace earlier immutable pins.
    original = input_registry(config)
    require(all(registry[p] == h for p,h in original.items()), 'V0 identity overrides are forbidden')
    check_identities(registry)
    return registry, config


def install_access_guard(registry, sources, output):
    """Audit project-file opens; deny every nonallowlisted read and protected write.

    Runs after imports/preflight construction. This catches accidental reads of
    full-period pipeline files and any consumed-test file without opening them.
    Standard library/runtime files outside the project are unaffected.
    """
    allowed = {str(Path(p).resolve()).casefold() for p in [*registry, *sources]}
    root, out = WORKSPACE.resolve(), Path(output).resolve()
    runtime = Path(sys.prefix).resolve()
    require(runtime == WORKSPACE/'.venv-mlp', 'Unexpected project runtime location')
    counters = {'approved_input_opens': 0, 'run_file_opens': 0, 'runtime_read_opens': 0, 'denied_opens': 0}
    def guard(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if not p.is_relative_to(root):
            return
        mode, flags = args[1], args[2]
        writing = (isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if p.is_relative_to(out):
            counters['run_file_opens'] += 1
            return
        if not writing and p.is_relative_to(runtime):
            counters['runtime_read_opens'] += 1
            return
        if not writing and str(p).casefold() in allowed:
            counters['approved_input_opens'] += 1
            return
        # Importlib may probe .pyc and safely fall back to allowlisted .py files.
        if not writing and p.suffix == '.pyc':
            raise FileNotFoundError('Use source under -B')
        counters['denied_opens'] += 1
        raise PermissionError(f'Stage-2 forbidden project file access: {p}')
    sys.addaudithook(guard)
    return counters
