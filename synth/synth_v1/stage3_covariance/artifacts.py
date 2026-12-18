"""Pinned historical identities and a separate Stage-3A output boundary."""
import json
import os
import sys
from pathlib import Path
from synth_v1.stage2.artifacts import sha256, write_json, require, check_identities
from .config import REPO, WORKSPACE, REFERENCE, OUTPUT_ROOT, CONFIG_ROOT, MANIFEST_HASHES

def verify_identities():
    registry = {str(REFERENCE/n): h for n,h in MANIFEST_HASHES.items()}
    check_identities(registry)
    provenance = json.loads((REFERENCE/'provenance.json').read_text())
    preflight = json.loads((REFERENCE/'preflight.json').read_text())
    artifacts = json.loads((REFERENCE/'artifact_hashes.json').read_text())
    for n,h in artifacts.items():
        path = (REFERENCE/n).resolve()
        require(path.is_relative_to(REFERENCE.resolve()), 'Escaping reference artifact path')
        registry[str(path)] = h
    for identities in [provenance['sources'], preflight['protected_input_hashes']]:
        for n,h in identities.items():
            p = Path(n)
            require(p.is_absolute() and p.resolve() == p.absolute() and p.is_relative_to(WORKSPACE), 'Invalid protected path')
            require('final_test' not in n.lower(), 'Forbidden historical input')
            require(n not in registry or registry[n] == h, 'Conflicting identity')
            registry[n] = h
    check_identities(registry)
    return registry

def source_hashes():
    paths = [*sorted((REPO/'synth_v1/stage3_covariance').glob('*.py')),
        *sorted((REPO/'tests').glob('test_v1_stage3_covariance_*.py')),
        *sorted(CONFIG_ROOT.glob('*.json')), REPO/'docs/V1_STAGE3_COVARIANCE_PROTOCOL.md']
    return {str(p):sha256(p) for p in paths}

def validate_output(path, new=True):
    p = Path(path).absolute()
    require(p.resolve().is_relative_to(OUTPUT_ROOT.resolve()) and p.resolve() != OUTPUT_ROOT.resolve(),
            'Stage-3A outputs must stay beneath the separate approved root')
    if new: require(not p.exists(), 'Refuse existing Stage-3A output')
    return p

def guard_checkpoint_path(path):
    validate_output(path, new=True)

def install_access_guard(registry, sources, output):
    allowed = {str(Path(p).resolve()).casefold() for p in [*registry,*sources]}
    root,out,runtime = WORKSPACE.resolve(),validate_output(output,new=False).resolve(),Path(sys.prefix).resolve()
    require(runtime == WORKSPACE/'.venv-mlp', 'Unexpected runtime')
    count = {'input_reads':0,'output_opens':0,'runtime_reads':0,'denied':0}
    def permitted_write(path):
        return Path(os.fsdecode(path)).resolve().is_relative_to(out)
    def guard(event,args):
        if event in ('os.remove','os.rmdir','os.mkdir','os.rename','os.chmod'):
            targets = args[:2] if event == 'os.rename' else args[:1]
            for target in targets:
                if isinstance(target,(str,bytes,os.PathLike)):
                    p=Path(os.fsdecode(target)).resolve()
                    if p.is_relative_to(root) and not permitted_write(p):
                        count['denied']+=1;raise PermissionError('Protected project mutation')
        if event != 'open' or not isinstance(args[0],(str,bytes,os.PathLike)): return
        p = Path(os.fsdecode(args[0])).resolve()
        if not p.is_relative_to(root): return
        mode,flags=args[1],args[2]
        write=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if p.is_relative_to(out): count['output_opens']+=1;return
        if not write and p.is_relative_to(runtime): count['runtime_reads']+=1;return
        if not write and str(p).casefold() in allowed: count['input_reads']+=1;return
        if not write and p.suffix=='.pyc': raise FileNotFoundError('Read pinned source under -B')
        count['denied']+=1
        raise PermissionError(f'Forbidden Stage-3A file access: {p}')
    sys.addaudithook(guard)
    return count
