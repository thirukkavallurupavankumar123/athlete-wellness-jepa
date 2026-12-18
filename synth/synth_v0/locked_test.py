"""One-time H7 final evaluation. No fitting, model selection or optimizer calls."""
from __future__ import annotations

import hashlib
import json
import platform
import contextlib
import io
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .calendar_features import CalendarWindows, DayStandardizer, VALUES, MASKS
from .calendar_pipeline import CalendarConfig, validate_window_manifest, training_day_mask
from .calendar_baselines import MeanReference, RidgeReference, history_predictions
from .calendar_metrics import level_metrics
from .soccermon import WELLNESS
from .supervised_mlp import prepare_inputs as mlp_inputs, reload_checkpoint as reload_mlp, predict_standardized
from .supervised_gru import prepare_daily_inputs, reload_gru_checkpoint
from .supervised_attention import prepare_inputs as fusion_inputs
from .attention_training import reload_fusion_checkpoint
from .jepa_training import reload_checkpoint as reload_jepa
from .jepa_attention import extract_representations
from .jepa_probes import FrozenProbe
from .mlp_data import read_json, load_development_windows
from .numerical_reproducibility import (
    POLICY, verify_validation_forecasts, reject_test_during_diagnostic,
)

SEEDS = (0, 1, 2)
ENDPOINTS = ['equal_athlete_MAE_std','equal_athlete_RMSE_std','sample_MAE_std','sample_RMSE_std']
ROOT_NAMES = {'pipeline':'pipeline_h7','baselines':'baselines_h7','mlp':'supervised_mlp_h7',
              'gru':'supervised_gru_h7','attention':'supervised_attention_h7','jepa':'jepa_attention_h7'}
PAIRS = [('attention_both','attention_wellness_only'),('attention_both','concat_both'),
         ('attention_both','gru_both'),('attention_both','rolling_mean_7d'),
         ('attention_both','persistence'),('attention_both','jepa_both'),
         ('concat_both','gru_both'),('concat_both','rolling_mean_7d'),
         ('mlp_both','gru_both'),('mlp_both','attention_both'),
         ('rolling_mean_7d','persistence'),('concat_both','concat_wellness_only'),
         ('gru_both','gru_wellness_only'),('mlp_both','mlp_wellness_only'),
         ('jepa_both','jepa_wellness_only')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def state_digest(model):
    """Identity of loaded tensors, independent of checkpoint serialization."""
    sha = hashlib.sha256()
    for name,tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        sha.update(name.encode()); sha.update(str(value.dtype).encode())
        sha.update(str(tuple(value.shape)).encode()); sha.update(value.numpy().tobytes())
    return sha.hexdigest()


def runtime_environment(repo):
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream): np.show_config()
    return {'python':platform.python_version(),'pytorch':torch.__version__,'numpy':np.__version__,
        'pandas':pd.__version__,'python_executable':sys.executable,'platform':platform.platform(),
        'device':'cpu','parameter_input_dtype':'float32','output_dtype':'float32 supervised; float64 inverse scaling and frozen probes',
        'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),
        'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only':torch.is_deterministic_algorithms_warn_only_enabled(),
        'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
        'cudnn_version':torch.backends.cudnn.version(),'mkldnn_enabled':torch.backends.mkldnn.enabled,
        'mha_fastpath_enabled':torch.backends.mha.get_fastpath_enabled(),
        'torch_build':torch.__config__.show(),'numpy_blas':stream.getvalue(),
        'batch_size':128,'batch_order':'exact saved manifest order; contiguous slices; oldest-to-newest seven calendar steps',
        'dataloader_used':False,'dataloader_shuffle':False,'workers':0,
        'seeds':'Python/NumPy/Torch reset to stored seed before reload; eval dropout consumes no RNG',
        'evaluation':'all modules eval, torch.no_grad, historical requires_grad flags',
        'git_commit':subprocess.check_output(['git','-c',f'safe.directory={repo.as_posix()}','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        'git_status':subprocess.check_output(['git','-c',f'safe.directory={repo.as_posix()}','status','--short'],cwd=repo,text=True)}


def verify_hashes(root, hashes):
    root = Path(root).resolve()
    for name,wanted in hashes.items():
        path = (root/name).resolve()
        if root not in path.parents or not path.is_file() or digest(path)!=wanted:
            raise ValueError(f'Frozen artifact/source hash differs: {path}')


def guard_unused_output(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Locked final evaluation cannot overwrite or repeat an existing run')


def guard_unconsumed_test(analysis):
    if (Path(analysis)/'LOCKED_FINAL_TEST_H7.json').exists():
        raise ValueError('H7 final test has already been committed; a different output path cannot authorize another run')


def check_test_manifest(manifest, original, cfg, expected_count=1671):
    expected = original.loc[original.split.eq('test') & original.cohort_inclusive].reset_index(drop=True)
    if not manifest.reset_index(drop=True).equals(expected) or len(manifest)!=expected_count:
        raise ValueError('Final test must match the exact saved inclusive target keys/count')
    if manifest.window_id.duplicated().any() or not manifest.split.eq('test').all():
        raise ValueError('Duplicate or non-test final keys')
    dates = pd.to_datetime(manifest.target_date)
    if not dates.between('2021-10-08','2021-12-31').all():
        raise ValueError('Final target dates violate locked bounds/purge')
    if expected_count==1671 and [str(dates.min().date()),str(dates.max().date())]!=['2021-10-08','2021-12-31']:
        raise ValueError('Final date coverage differs from the locked manifest')
    development = original.loc[original.split.isin(['train','val'])]
    if set(manifest.window_id)&set(development.window_id):
        raise ValueError('Final test overlaps development forecast keys')
    pairs = set(zip(manifest.athlete_id,manifest.target_date))
    if len(pairs)!=len(manifest) or pairs & set(zip(development.athlete_id,development.target_date)):
        raise ValueError('Final athlete/date forecast keys duplicate or overlap development')
    expected_dates = dates.to_numpy(dtype='datetime64[D]')[:,None]+np.arange(-7,0).astype('timedelta64[D]')[None,:]
    history = manifest[[f'history_{i:02d}_date' for i in range(1,8)]].to_numpy(dtype='datetime64[D]')
    if cfg!=CalendarConfig() or not np.array_equal(history,expected_dates) or np.any(history[:,0]<np.datetime64('2021-10-01')):
        raise ValueError('Final history is not the frozen purged seven-calendar-day history')


def gather_locked_windows(day, manifest, scaler, cfg):
    """Same saved transform/gather contract, separately restricted to test targets."""
    reject_test_during_diagnostic()
    if cfg!=CalendarConfig() or manifest.empty or not manifest.split.eq('test').all():
        raise ValueError('Locked gather accepts test targets only')
    validate_window_manifest(day,manifest,cfg)
    dates = manifest.target_date.to_numpy(dtype='datetime64[D]')
    if cfg!=CalendarConfig() or not np.all((dates>=np.datetime64('2021-10-08')) & (dates<=np.datetime64('2021-12-31'))):
        raise ValueError('Locked gather rejects development/purged dates')
    h = manifest[[f'history_{i:02d}_day_index' for i in range(1,8)]].to_numpy()
    rows = day.iloc[h.ravel()]
    training,wellness,metadata = scaler.transform_rows(rows)
    y = day.iloc[manifest.target_day_index.to_numpy()][WELLNESS].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError('Locked targets must be complete')
    z = (y-scaler.wellness_mean)/scaler.wellness_scale
    n = len(manifest)
    return CalendarWindows(training.reshape(n,7,6),wellness.reshape(n,7,14),metadata.reshape(n,7,6),
        rows.training_observed.to_numpy(bool).reshape(n,7),rows.wellness_observed.to_numpy(bool).reshape(n,7),
        y,z,np.concatenate([z,np.ones_like(z)],axis=1),rows[WELLNESS].to_numpy(float).reshape(n,7,7),
        manifest.athlete_id.to_numpy(str),manifest.team.to_numpy(str),dates,manifest.window_id.to_numpy(str),
        manifest.cohort_training_present.to_numpy(bool))


def score_locked(windows, prediction, scaler, reference, manifest):
    reject_test_during_diagnostic()
    dates = windows.target_date.astype('datetime64[D]')
    if not np.all((dates>=np.datetime64('2021-10-08')) & (dates<=np.datetime64('2021-12-31'))):
        raise ValueError('Locked scoring accepts final test dates only')
    if not manifest.split.eq('test').all() or not np.array_equal(windows.window_id,manifest.window_id.to_numpy(str)) or not np.array_equal(windows.athlete_id,manifest.athlete_id.to_numpy(str)) or not np.array_equal(dates,manifest.target_date.to_numpy(dtype='datetime64[D]')):
        raise ValueError('Locked scoring keys/IDs/dates differ from manifest')
    return level_metrics(windows.y_raw,prediction,windows.athlete_id,scaler.wellness_scale,reference)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    stage: str
    variant: str
    seed: int
    fusion: str | None = None

    def directory(self, roots):
        label = self.name if self.stage=='attention' else self.variant
        return roots[self.stage]/label/f'seed_{self.seed}'


def model_specs():
    return [ModelSpec(name,stage,variant,seed,fusion) for name,stage,variant,fusion in [
        ('attention_both','attention','both','attention'),
        ('attention_wellness_only','attention','wellness_only','attention'),
        ('concat_both','attention','both','concat'),
        ('concat_wellness_only','attention','wellness_only','concat'),
        ('gru_both','gru','both',None),('gru_wellness_only','gru','wellness_only',None),
        ('mlp_both','mlp','both',None),('mlp_wellness_only','mlp','wellness_only',None),
        ('jepa_both','jepa','both',None),
        ('jepa_wellness_only','jepa','wellness_only',None)] for seed in SEEDS]


def load_selected(spec, roots, protocols):
    path = spec.directory(roots)/'best_checkpoint.pt'
    fingerprint = protocols[spec.stage]['data_fingerprint']
    if spec.stage=='attention':
        model,cp = reload_fusion_checkpoint(path,spec.variant,fingerprint,spec.fusion)
    elif spec.stage=='gru':
        model,cp = reload_gru_checkpoint(path,spec.variant,fingerprint)
    elif spec.stage=='mlp':
        model,cp = reload_mlp(path,spec.variant,fingerprint)
    else:
        model,cp = reload_jepa(path,spec.variant,fingerprint)
    if cp['seed']!=spec.seed or cp['config']!=protocols[spec.stage]['config']:
        raise ValueError('Checkpoint seed/config differs from frozen selection')
    history = pd.read_csv(spec.directory(roots)/'training_history.csv')
    selected = pd.read_csv(roots[spec.stage]/'seed_scores.csv')
    label = spec.name if spec.stage=='attention' else spec.variant
    row = selected.loc[selected.variant.eq(label)&selected.seed.eq(spec.seed)]
    score = cp['validation_primary_MAE'] if spec.stage=='jepa' else cp['validation_primary_score']
    best = history.loc[history.validation_primary_MAE.idxmin()]
    if len(row)!=1 or int(row.iloc[0].best_epoch)!=cp['epoch'] or int(best.epoch)!=cp['epoch'] or not np.isclose(score,row.iloc[0].validation_primary_MAE,rtol=0,atol=1e-12) or not np.isclose(score,best.validation_primary_MAE,rtol=0,atol=1e-12):
        raise ValueError('Checkpoint differs from already-selected validation minimum')
    if spec.stage in ['attention','gru','jepa']:
        entries = read_json(roots[spec.stage]/'checkpoint_manifest.json')
        entry = [e for e in entries if e['variant']==label and e['seed']==spec.seed]
        if len(entry)!=1 or digest(path)!=entry[0]['sha256'] or int(entry[0]['best_epoch'])!=cp['epoch']:
            raise ValueError('Frozen checkpoint manifest mismatch')
    probe = FrozenProbe.load(spec.directory(roots)/'selected_prediction_probe.npz') if spec.stage=='jepa' else None
    # Preserve the historical parameter flags. Blanket freezing changed CPU
    # float32 inference numerics despite identical weights. No-grad below
    # freezes execution without changing the reload execution conditions.
    model.eval()
    return model,probe,cp


@torch.no_grad()
def predict_selected(spec, model, probe, windows, scaler):
    if any(p.grad is not None for p in model.parameters()) or any(module.training for module in model.modules()):
        raise ValueError('Final inference must be frozen and eval-only')
    expected = getattr(model,'_historical_requires_grad_flags',None)
    if expected is not None and {name:p.requires_grad for name,p in model.named_parameters()}!=expected:
        raise ValueError('Historical requires_grad flags changed before inference')
    if spec.stage=='jepa':
        # No future observation or target encoder call enters final forecasting.
        representation = extract_representations(model,fusion_inputs(windows,spec.variant))['prediction']
        return probe.predict(representation)
    x = (mlp_inputs(windows,spec.variant) if spec.stage=='mlp' else
         prepare_daily_inputs(windows,spec.variant) if spec.stage=='gru' else fusion_inputs(windows,spec.variant))
    return predict_standardized(model,x,128).astype(float)*scaler.wellness_scale+scaler.wellness_mean


def load_baselines(roots, scaler):
    table = pd.read_csv(roots['baselines']/'athlete_training_means.csv').set_index('athlete_id')[WELLNESS]
    if table.index.duplicated().any():
        raise ValueError('Frozen training means have duplicate IDs')
    means = MeanReference(table,scaler.wellness_mean.copy(),set(table.index))
    ridges = {}
    for variant in ['both','wellness_only']:
        with np.load(roots['baselines']/f'ridge_{variant}.npz',allow_pickle=False) as saved:
            ridges[variant] = RidgeReference(**{key:saved[key].copy() for key in RidgeReference.__dataclass_fields__})
        selection = pd.read_csv(roots['baselines']/'ridge_validation_selection.csv')
        chosen = selection.loc[selection.model.eq(f'ridge_{variant}') & selection.selected]
        if len(chosen)!=7 or chosen.variable.duplicated().any() or not np.array_equal(chosen.set_index('variable').loc[WELLNESS,'alpha'].to_numpy(),ridges[variant].alphas):
            raise ValueError('Saved ridge alpha differs from validation selection')
    return means,ridges


def baseline_predictions(windows, means, ridges):
    predictions,_ = history_predictions(windows,means)
    for variant,ridge in ridges.items():
        predictions[f'ridge_{variant}'] = ridge.predict(windows.flat_features(variant))
    return predictions


def preflight(analysis, repo):
    from run_calendar_baselines import load_verified_pipeline
    roots = {name:Path(analysis)/directory for name,directory in ROOT_NAMES.items()}
    diagnostic_root = Path(analysis)/'validation_reproducibility_h7'
    resolution = read_json(diagnostic_root/'resolution.json')
    if resolution['status']!='resolved_validation_only' or resolution['test_scored'] or resolution['policy']!=POLICY:
        raise ValueError('Validation-only resolution or predeclared tolerance changed')
    if digest(Path(repo)/'synth_v0/numerical_reproducibility.py')!=resolution['code_sha256']['synth_v0/numerical_reproducibility.py']:
        raise ValueError('Resolved numerical policy implementation changed')
    diagnostic_proof = read_json(diagnostic_root/'verification.json')
    verify_hashes(diagnostic_root,diagnostic_proof['artifact_sha256'])
    historical = {(row['model'],row['seed']):row for row in read_json(diagnostic_root/'checkpoint_diagnostics.json')}
    environment = runtime_environment(Path(repo))
    diagnosed_environment = read_json(diagnostic_root/'environment.json')
    for key in ['python','pytorch','numpy','pandas','python_executable','device','torch_threads','torch_interop_threads',
                'deterministic_algorithms','deterministic_warn_only','cuda_build','cuda_available','cudnn_version',
                'mkldnn_enabled','mha_fastpath_enabled','torch_build','numpy_blas']:
        if environment[key]!=diagnosed_environment[key]:
            raise ValueError(f'Final runtime differs from resolved validation conditions: {key}')
    proofs,protocols = {},{}
    for name,root in roots.items():
        proofs[name] = read_json(root/'verification.json')
        verify_hashes(root,proofs[name]['artifact_sha256'])
        protocol_file = 'baseline_protocol.json' if name=='baselines' else 'mlp_protocol.json' if name=='mlp' else 'pipeline_contract.json' if name=='pipeline' else 'protocol.json'
        protocols[name] = read_json(root/protocol_file)
        if name not in ['pipeline','baselines'] and (protocols[name].get('test_evaluation_performed') is not False or proofs[name].get('test_evaluation_performed') is not False):
            raise ValueError('Prior stage does not attest untouched final evaluation')
        hashes = protocols[name].get('code_sha256',proofs[name].get('code_sha256',{}))
        verify_hashes(repo,hashes)
    if protocols['baselines']['test_evaluation_performed'] or protocols['baselines']['test_targets_used_for_selection'] or protocols['baselines']['test_predictions_or_tensors_written']:
        raise ValueError('Baseline test information was already used')
    # Compare provenance snapshots, not only the hashes claimed by current files.
    for name,old in proofs['jepa']['reference_artifact_sha256'].items():
        for filename,sha in old.items():
            if proofs[name]['artifact_sha256'].get(filename)!=sha:
                raise ValueError('Prior development provenance snapshot changed')
    pipeline_sha = digest(roots['pipeline']/'verification.json')
    if protocols['baselines']['raw_pipeline_sha256']!=pipeline_sha:
        raise ValueError('Raw pipeline differs from saved baseline normalization')
    day,original,cfg,_,_ = load_verified_pipeline(roots['pipeline'])
    source = read_json(roots['pipeline']/'source_manifest.json')
    verify_hashes(Path(source['root']),{entry['path']:entry['sha256'] for entry in source['sources']})
    manifest = original.loc[original.split.eq('test') & original.cohort_inclusive].reset_index(drop=True)
    check_test_manifest(manifest,original,cfg)
    validate_window_manifest(day,manifest,cfg)
    scaler_bytes = (roots['baselines']/'normalization.json').read_bytes()
    scaler = DayStandardizer.from_dict(json.loads(scaler_bytes))
    provenance = scaler.provenance
    if provenance['fold'] is not None or provenance['permitted_date_range']!=[cfg.train_start,cfg.train_end] or provenance['last_fit_date']!=cfg.train_end:
        raise ValueError('Frozen normalization provenance is not train-only')
    # Verify the existing fit-row hash; do not estimate any mean/SD again.
    train_days = day.loc[training_day_mask(day,cfg)]
    raw = train_days[['athlete_id','date',*VALUES,*MASKS]].to_csv(index=False,date_format='%Y-%m-%d',lineterminator='\n').encode('utf-8')
    if hashlib.sha256(raw).hexdigest()!=provenance['fit_rows_sha256'] or len(train_days)!=provenance['unique_calendar_rows'] or sorted(train_days.athlete_id.unique())!=provenance['fit_athlete_ids']:
        raise ValueError('Saved scaler training-row fingerprint differs')
    for name in ['mlp','gru','attention','jepa']:
        if (roots[name]/'normalization.json').read_bytes()!=scaler_bytes:
            raise ValueError('Model scaler differs from frozen training scaler')
        for split in ['train','validation']:
            if (roots[name]/f'{split}_window_manifest.csv').read_bytes()!=(roots['baselines']/f'{split}_window_manifest.csv').read_bytes():
                raise ValueError('Selected model development target manifest differs')
    train,_,train_manifest = load_development_windows(roots['baselines'],roots['pipeline'],'train')
    val,_,_ = load_development_windows(roots['baselines'],roots['pipeline'],'validation')
    means,ridges = load_baselines(roots,scaler)
    models,records = {},[]
    for spec in model_specs():
        random.seed(spec.seed); np.random.seed(spec.seed); torch.manual_seed(spec.seed)
        model,probe,cp = load_selected(spec,roots,protocols)
        flags = {name:p.requires_grad for name,p in model.named_parameters()}
        old = historical.get((spec.name,spec.seed))
        if old is not None:
            if flags!=old['parameter_requires_grad_flags'] or digest(spec.directory(roots)/'best_checkpoint.pt')!=old['checkpoint_sha256']:
                raise ValueError('Checkpoint flags/identity differ from resolved validation diagnosis')
        elif spec.stage=='jepa' or not all(flags.values()):
            raise ValueError('Added frozen supervised control must preserve original trainable reload flags')
        model._historical_requires_grad_flags = flags.copy()
        before_state = state_digest(model)
        prediction = predict_selected(spec,model,probe,val,scaler)
        directory = spec.directory(roots)
        filename = 'validation_predictions.csv' if spec.stage=='mlp' else 'predictions_validation.csv'
        saved = pd.read_csv(directory/filename)
        selected_score = cp['validation_primary_MAE'] if spec.stage=='jepa' else cp['validation_primary_score']
        validation_reproducibility = verify_validation_forecasts(val,scaler,saved,prediction,selected_score)
        standardized_exact = None
        if spec.stage!='jepa':
            inputs = (mlp_inputs(val,spec.variant) if spec.stage=='mlp' else
                      prepare_daily_inputs(val,spec.variant) if spec.stage=='gru' else fusion_inputs(val,spec.variant))
            std = predict_standardized(model,inputs,128)
            std_filename = 'validation_standardized_predictions.npy' if spec.stage=='mlp' else 'predictions_standardized_validation.npy'
            standardized_exact = bool(np.array_equal(std,np.load(directory/std_filename,allow_pickle=False)))
            if not standardized_exact:
                raise ValueError('Historical supervised standardized validation array differs bitwise')
        if state_digest(model)!=before_state:
            raise ValueError('Loaded model tensor state changed during validation replay')
        path = directory/'best_checkpoint.pt'
        record = {**asdict(spec),'path':str(path.resolve()),'sha256':digest(path),
                  'validation_selected_epoch':cp['epoch'],'data_fingerprint':cp['data_fingerprint'],
                  'parameters':sum(p.numel() for p in model.parameters()),'validation_reload_reproduced':True,
                  'validation_reproducibility':validation_reproducibility,
                  'parameter_requires_grad_flags':flags,'historical_flags_preserved':True,
                  'module_eval':all(not module.training for module in model.modules()),
                  'inference_no_grad':True,'validation_standardized_bitwise_exact':standardized_exact,
                  'loaded_state_sha256':before_state}
        if probe is not None:
            record.update(probe_path=str((directory/'selected_prediction_probe.npz').resolve()),
                          probe_sha256=digest(directory/'selected_prediction_probe.npz'),probe_alphas=probe.alphas.tolist())
        models[(spec.name,spec.seed)] = (spec,model,probe)
        records.append(record)
    saved_baseline = pd.read_csv(roots['baselines']/'validation_predictions.csv')
    for name,prediction in baseline_predictions(val,means,ridges).items():
        saved = saved_baseline.loc[saved_baseline.model.eq(name)]
        saved = saved.set_index('window_id').loc[val.window_id]
        if not np.allclose(saved[[f'prediction_{v}' for v in WELLNESS]],prediction,rtol=0,atol=1e-12):
            raise ValueError('Frozen baseline inference fails validation reproduction')
    counts = {'inclusive':len(manifest),'training_present':int(manifest.cohort_training_present.sum()),
              'no_training_history':int(manifest.cohort_no_training_history.sum()),'athletes':int(manifest.athlete_id.nunique()),
              'known_training_athletes':int(manifest.loc[manifest.athlete_id.isin(train.athlete_id),'athlete_id'].nunique()),
              'newly_appearing_athletes':int(manifest.loc[~manifest.athlete_id.isin(train.athlete_id),'athlete_id'].nunique())}
    return roots,proofs,protocols,day,manifest,cfg,scaler,train_manifest,models,records,means,ridges,counts


def run_final(analysis, out, repo):
    reject_test_during_diagnostic()
    from run_supervised_mlp import paired_seed_mean_comparison
    analysis,out,repo = Path(analysis).resolve(),Path(out).resolve(),Path(repo).resolve()
    if out==analysis or analysis not in out.parents or any((analysis/d)==out or (analysis/d) in out.parents for d in ROOT_NAMES.values()):
        raise ValueError('Final artifacts must be a separate analysis subdirectory')
    guard_unused_output(out)
    guard_unconsumed_test(analysis)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    prepared = preflight(analysis,repo)  # Failure stops before final tensors/inference.
    roots,proofs,protocols,day,manifest,cfg,scaler,train_manifest,models,records,means,ridges,counts = prepared
    with (analysis/'LOCKED_FINAL_TEST_H7.json').open('x',encoding='utf-8') as stream:
        json.dump({'version':'locked-final-h7-v1','out':str(out),'status':'committed_once_after_preflight',
                   'checkpoint_sha256':[record['sha256'] for record in records],'no_automatic_rerun':True},stream,indent=2)
    out.mkdir(parents=True,exist_ok=True)
    # Exclusive creation is the irreversible one-time run marker. Never auto-resume.
    with (out/'RUN_LOCK.json').open('x',encoding='utf-8') as stream:
        json.dump({'status':'preflight_passed_evaluation_committed','no_automatic_rerun':True},stream,indent=2)
    write_json(out/'preflight.json',{'status':'passed','counts':counts,'checks':[
        'exact saved H7 keys and dates','no development overlap','purge/calendar/source-row integrity',
        'pipeline/source/development/code hashes','unique-training-day scaler provenance',
        'validation-selected checkpoints and ridge alphas','all selected inference reproduces validation',
        'prior stages attest no final-test scoring','historical requires_grad flags preserved',
        'all 24 supervised standardized validation arrays bitwise identical','runtime matches resolved diagnosis',
        'eval/no-grad, shuffle=False, exact manifest order'],'untouched_evidence':'saved development protocol/provenance; raw test calendars existed but no prior test model tensors/predictions/scores',
        'selected_neural_checkpoints':len(records),'frozen_baselines':7,
        'test_scored_during_preflight':False})
    write_json(out/'environment.json',runtime_environment(repo))
    write_json(out/'input_identity.json',{
        name:{'root':str(root),'verification_sha256':digest(root/'verification.json'),
              'artifact_sha256':proofs[name]['artifact_sha256'],
              'source_code_sha256':protocols[name].get('code_sha256',proofs[name].get('code_sha256',{}))}
        for name,root in roots.items()})
    (out/'reproducibility_history.md').write_bytes((analysis.parent/'FINAL_TEST_REVIEW.md').read_bytes())
    write_json(out/'checkpoint_manifest.json',records)
    baseline_models = []
    for name in ['ridge_both','ridge_wellness_only','rolling_mean_7d','rolling_mean_3d','persistence','athlete_mean','population_mean']:
        paths = [roots['baselines']/'normalization.json',roots['baselines']/'athlete_training_means.csv']
        if name.startswith('ridge_'): paths.append(roots['baselines']/f'{name}.npz')
        entry = {'name':name,'stage':'baselines','seed':None,'fit':'frozen train-only artifact','role':'secondary control',
                 'artifacts':{str(path.resolve()):digest(path) for path in paths}}
        if name.startswith('ridge_'): entry['alphas'] = ridges[name.removeprefix('ridge_')].alphas.tolist()
        baseline_models.append(entry)
    model_manifest = [{'name':spec.name,'stage':spec.stage,'seed':spec.seed,'variant':spec.variant,
                       'role':'primary scalable backbone control' if spec.name=='attention_both' else 'original future-latent hypothesis' if spec.stage=='jepa' else 'later diagnostic control'} for spec in model_specs()]+baseline_models
    write_json(out/'model_manifest.json',model_manifest)
    validation_references = {}
    for spec in model_specs():
        if spec.name in validation_references: continue
        saved_scores = pd.read_csv(roots[spec.stage]/'seed_scores.csv')
        label = spec.name if spec.stage=='attention' else spec.variant
        selected_scores = saved_scores.loc[saved_scores.variant.eq(label),'validation_primary_MAE']
        validation_references[spec.name] = {'mean':float(selected_scores.mean()),'std':float(selected_scores.std(ddof=1)),'count':len(selected_scores)}
    baseline_metrics = pd.read_csv(roots['baselines']/'validation_metrics.csv')
    for row in baseline_metrics.loc[baseline_metrics.cohort.eq('inclusive')&baseline_metrics.variable.eq('ALL')].itertuples():
        validation_references[row.model] = {'mean':row.equal_athlete_MAE_std,'count':1}
    code_names = ['run_final_test.py','synth_v0/locked_test.py','synth_v0/numerical_reproducibility.py',
                  'tests/test_locked_test.py','tests/test_numerical_reproducibility.py','tools/verify_final_test_artifacts.py']
    protocol = {'version':'locked-final-h7-v1','test_dates':['2021-10-08','2021-12-31'],'counts':counts,
        'history_days':7,'seeds':[0,1,2],'primary_model':'attention_both','primary_selection_source':'validation; unchanged by test results',
        'project_history':'JEPA future-latent prediction was the original Synth hypothesis; supervised MLP/GRU/attention/concat were added later as diagnostics and controls',
        'jepa_role':'original representation-learning hypothesis; frozen probe forecasting comparison',
        'neural_inference':'saved validation-best state, eval/no-grad, historical requires_grad flags, no checkpoint averaging',
        'normalization':'exact saved unique-training-day mean/SD; no refit','normalization_sha256':digest(roots['baselines']/'normalization.json'),
        'validation_reproducibility_policy':POLICY,
        'baselines':'saved train means/population/coefficients and validation alphas; original H7/last-observed fallback policy',
        'strict_wellness_only':'exact existing zero values/masks/training token/observed/seen/gap preparation',
        'primary_metric':'equal-athlete standardized MAE averaged across seven wellness variables',
        'secondary_metrics':ENDPOINTS,'rmse_convention':'mean athlete-wise RMSE, then mean train-SD-standardized variables',
        'paired_comparisons':PAIRS,'bootstrap':{'replicates':1000,'seed':1729,'cluster':'whole athlete','interval':'paired percentile 95%',
            'seed_protocol':'average individual-seed errors; never ensemble; sample seed SD reported separately'},
        'subgroups':['inclusive','training_present','no_training_history','known_training_athlete','newly_appearing_athlete'],
        'known_athlete_definition':'contributed eligible training forecast windows, identical to previous neural stages',
        'dynamics':'not scored; positive adjacent-change correlation alone is not evidence of learned dynamics',
        'training_performed':False,'scalers_or_probes_refitted':False,'selection_on_test':False,'prediction_clipping':False,
        'runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,
                   'device':'cpu','threads':1,'batch_size':128,'deterministic_algorithms':True,
                   'dataloader_used':False,'dataloader_shuffle':False,'workers':0,'ordered_contiguous_slices':True},
        'environment_sha256':digest(out/'environment.json'),
        'validation_resolution_sha256':digest(analysis/'validation_reproducibility_h7/resolution.json'),
        'model_configurations':17,'neural_checkpoints':30,'forecast_groups':37,
        'source_protocol_sha256':{name:digest(root/('mlp_protocol.json' if name=='mlp' else 'baseline_protocol.json' if name=='baselines' else 'pipeline_contract.json' if name=='pipeline' else 'protocol.json')) for name,root in roots.items()},
        'code_sha256':{name:digest(repo/name) for name in code_names},
        'validation_references':validation_references}
    write_json(out/'final_protocol.json',protocol)
    (out/'normalization.json').write_bytes((roots['baselines']/'normalization.json').read_bytes())
    manifest.to_csv(out/'test_window_manifest.csv',index=False,lineterminator='\n')
    windows = gather_locked_windows(day,manifest,scaler,cfg)
    predictions = {(name,None):p for name,p in baseline_predictions(windows,means,ridges).items()}
    for key,(spec,model,probe) in models.items():
        predictions[key] = predict_selected(spec,model,probe,windows,scaler)
        record = next(row for row in records if row['name']==spec.name and row['seed']==spec.seed)
        if state_digest(model)!=record['loaded_state_sha256']:
            raise ValueError('Model tensor state changed during final inference; do not rerun')
    # Persist every forecast before computing any score. No model is touched again.
    known = np.isin(windows.athlete_id,train_manifest.athlete_id)
    frames = []
    for (name,seed),prediction in predictions.items():
        if prediction.shape!=(len(manifest),7) or not np.isfinite(prediction).all():
            raise ValueError('Final prediction contract failed; do not rerun')
        frame = pd.DataFrame({'window_id':windows.window_id,'athlete_id':windows.athlete_id,'team':windows.team,
            'target_date':windows.target_date.astype(str),'model_name':name,'seed':seed,
            'training_present_cohort':windows.training_present_cohort,'known_training_athlete':known})
        for i,variable in enumerate(WELLNESS):
            frame[f'actual_{variable}'] = windows.y_raw[:,i]
            frame[f'prediction_{variable}'] = prediction[:,i]
        frames.append(frame)
    pd.concat(frames,ignore_index=True).to_csv(out/'predictions_test.csv',index=False,lineterminator='\n')
    from dataclasses import fields
    cohorts = {'inclusive':np.ones(len(manifest),bool),'training_present':windows.training_present_cohort,
        'no_training_history':~windows.training_present_cohort,'known_training_athlete':known,'newly_appearing_athlete':~known}
    tables = []
    for (name,seed),prediction in predictions.items():
        for cohort,take in cohorts.items():
            if not take.any(): continue
            subset = CalendarWindows(**{field.name:getattr(windows,field.name)[take] for field in fields(windows)})
            table = score_locked(subset,prediction[take],scaler,predictions[('persistence',None)][take],manifest.loc[take])
            table.insert(0,'model_name',name); table.insert(1,'seed',seed); table.insert(2,'cohort',cohort)
            tables.append(table)
    full = pd.concat(tables,ignore_index=True)
    inclusive = full.loc[full.cohort.eq('inclusive')]
    inclusive.loc[inclusive.variable.eq('ALL')].to_csv(out/'test_metrics.csv',index=False,lineterminator='\n')
    inclusive.loc[inclusive.variable.ne('ALL')].to_csv(out/'per_variable_test_metrics.csv',index=False,lineterminator='\n')
    full.to_csv(out/'subgroup_metrics.csv',index=False,lineterminator='\n')
    for data,groupby,columns,name in [
        (full.loc[full.variable.eq('ALL')],['model_name','cohort'],ENDPOINTS,'subgroup_seed_summary.csv'),
        (inclusive.loc[inclusive.variable.eq('ALL')],['model_name'],ENDPOINTS,'seed_test_summary.csv'),
        (inclusive.loc[inclusive.variable.ne('ALL')],['model_name','variable'],['equal_athlete_MAE_raw','equal_athlete_RMSE_raw','sample_MAE_raw','sample_RMSE_raw'],'raw_unit_seed_summary.csv')]:
        summary = data.groupby(groupby,sort=False)[columns].agg(['mean','std','count'])
        summary.columns = [f'{a}_seed_{b}' for a,b in summary.columns]
        summary.reset_index().to_csv(out/name,index=False,lineterminator='\n')
    def pred_list(name,take):
        keys = [(name,s) for s in SEEDS] if (name,0) in predictions else [(name,None)]
        return [predictions[key][take] for key in keys]
    comparisons,per_seed = [],[]
    for cohort,take in cohorts.items():
        if not take.any(): continue
        for name,reference in PAIRS:
            row = paired_seed_mean_comparison(windows.y_raw[take],pred_list(name,take),pred_list(reference,take),windows.athlete_id[take],scaler.wellness_scale,name,reference,cohort)
            row['bootstrap_seed'] = row.pop('seed'); comparisons.append(row)
            comparison_seeds = SEEDS if (name,0) in predictions or (reference,0) in predictions else [None]
            for seed in comparison_seeds:
                model_p = predictions[(name,seed) if (name,seed) in predictions else (name,None)][take]
                ref_p = predictions[(reference,seed) if (reference,seed) in predictions else (reference,None)][take]
                row = paired_seed_mean_comparison(windows.y_raw[take],[model_p],[ref_p],windows.athlete_id[take],scaler.wellness_scale,name,reference,cohort)
                row['bootstrap_seed'] = row.pop('seed'); row['model_seed'] = seed; per_seed.append(row)
    pd.DataFrame(comparisons).to_csv(out/'paired_athlete_intervals.csv',index=False,lineterminator='\n')
    pd.DataFrame(per_seed).to_csv(out/'comparisons_per_seed.csv',index=False,lineterminator='\n')
    for name,root in roots.items():
        verify_hashes(root,proofs[name]['artifact_sha256'])
    verify_hashes(repo,protocol['code_sha256'])
    write_json(out/'verification.json',{'version':'locked-final-h7-v1','preflight_passed':True,
        'test_evaluation_performed':True,'training_performed':False,'normalization_refitted':False,'probes_refitted':False,
        'checkpoints_changed':False,'test_used_for_selection':False,'all_forecasts_on_identical_keys':True,
        'source_artifacts_hash_checked_before_and_after':True,'validation_inference_reproduced_all_selected':True,
        'historical_parameter_flags_preserved':True,'loaded_model_tensor_states_unchanged':True,
        'supervised_validation_arrays_bitwise_exact':24,'neural_checkpoints_evaluated':30,'forecast_groups':37,
        'global_run_lock_sha256':digest(analysis/'LOCKED_FINAL_TEST_H7.json'),
        'prior_stage_evidence':{name:{'verification_sha256':digest(root/'verification.json'),'artifact_sha256':proofs[name]['artifact_sha256']} for name,root in roots.items()},
        'artifact_sha256':{str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='verification.json'}})
    print(pd.read_csv(out/'seed_test_summary.csv')[['model_name','equal_athlete_MAE_std_seed_mean','equal_athlete_MAE_std_seed_std']].to_string(index=False))
    return full
