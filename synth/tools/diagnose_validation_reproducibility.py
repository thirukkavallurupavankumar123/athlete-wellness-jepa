"""Validate saved states and explain numeric drift without loading test tensors."""
from pathlib import Path
import argparse
import contextlib
import io
import json
import platform
import random
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from synth_v0.locked_test import (
    ROOT_NAMES,digest,verify_hashes,model_specs,load_selected,predict_selected,
    load_baselines,baseline_predictions,write_json,
)
from synth_v0.mlp_data import read_json,load_development_windows
from synth_v0.calendar_baselines import equal_athlete_mae
from synth_v0.numerical_reproducibility import POLICY,difference_stats,verify_validation_forecasts,validation_diagnostic
from synth_v0.soccermon import WELLNESS


def environment():
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream): np.show_config()
    return {'python':platform.python_version(),'pytorch':torch.__version__,'numpy':np.__version__,
        'pandas':pd.__version__,'python_executable':sys.executable,'device':'cpu','parameter_input_dtype':'float32',
        'output_dtype':'float32 supervised; float64 saved ridge/JEPA readout',
        'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),
        'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'deterministic_warn_only':torch.is_deterministic_algorithms_warn_only_enabled(),
        'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'cudnn_version':torch.backends.cudnn.version(),
        'mkldnn_enabled':torch.backends.mkldnn.enabled,'mha_fastpath_enabled':torch.backends.mha.get_fastpath_enabled(),
        'torch_build':torch.__config__.show(),'numpy_blas':stream.getvalue(),
        'batch_size':128,'batch_order':'saved validation manifest order, oldest-to-newest calendar steps; contiguous N slices',
        'dataloader_used':False,'dataloader_shuffle':False,'workers':0,
        'seeds':'Python/NumPy/Torch reset to the stored model seed 0/1/2 before reload; dropout eval, inference consumes no RNG',
        'evaluation':'every module eval; torch.no_grad; original reload parameter flags preserved',
        'git_commit':subprocess.check_output(['git','-c',f'safe.directory={CODE.as_posix()}','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
        'git_status':subprocess.check_output(['git','-c',f'safe.directory={CODE.as_posix()}','status','--short'],cwd=CODE,text=True)}


def run(analysis,out):
    analysis,out = Path(analysis).resolve(),Path(out).resolve()
    roots = {name:analysis/directory for name,directory in ROOT_NAMES.items()}
    if out==analysis or analysis not in out.parents or out==analysis/'final_test_h7' or any(root==out or root in out.parents for root in roots.values()):
        raise ValueError('Diagnostic output must be separate from frozen artifacts and final evaluation')
    if (analysis/'final_test_h7/predictions_test.csv').exists() or (analysis/'LOCKED_FINAL_TEST_H7.json').exists():
        raise ValueError('Diagnostic assumes final test has not been evaluated/consumed')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    proofs,protocols,identity = {},{},{}
    for name,root in roots.items():
        proofs[name] = read_json(root/'verification.json')
        verify_hashes(root,proofs[name]['artifact_sha256'])
        file = 'pipeline_contract.json' if name=='pipeline' else 'baseline_protocol.json' if name=='baselines' else 'mlp_protocol.json' if name=='mlp' else 'protocol.json'
        protocols[name] = read_json(root/file)
        verify_hashes(CODE,protocols[name].get('code_sha256',proofs[name].get('code_sha256',{})))
        identity[name] = {'root':str(root),'verification_sha256':digest(root/'verification.json'),
                          'protocol_config_sha256':digest(root/file),'artifact_sha256':proofs[name]['artifact_sha256'],
                          'source_code_sha256':protocols[name].get('code_sha256',proofs[name].get('code_sha256',{}))}
    for name,old in proofs['jepa']['reference_artifact_sha256'].items():
        if any(proofs[name]['artifact_sha256'].get(file)!=sha for file,sha in old.items()):
            raise ValueError('Previously verified artifact snapshot differs')
    val,scaler,val_manifest = load_development_windows(roots['baselines'],roots['pipeline'],'validation')
    normalization = (roots['baselines']/'normalization.json').read_bytes()
    for name in ['mlp','gru','attention','jepa']:
        if (roots[name]/'normalization.json').read_bytes()!=normalization or (roots[name]/'validation_window_manifest.csv').read_bytes()!=(roots['baselines']/'validation_window_manifest.csv').read_bytes():
            raise ValueError('Exact scaler/validation manifest bytes differ')
        if protocols[name]['test_evaluation_performed'] or proofs[name]['test_evaluation_performed']:
            raise ValueError('Prior stage already evaluated final test')
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'artifact_identity.json',identity)
    write_json(out/'environment.json',environment())
    write_json(out/'tolerance_policy.json',POLICY)
    details,rows,controlled,first_trace,operator_trace = [],[],[],[],[]
    with validation_diagnostic():
        for spec in model_specs():
            random.seed(spec.seed); np.random.seed(spec.seed); torch.manual_seed(spec.seed)
            model,probe,cp = load_selected(spec,roots,protocols)
            before = {name:value.clone() for name,value in model.state_dict().items()}
            flags = {name:p.requires_grad for name,p in model.named_parameters()}
            directory = spec.directory(roots)
            saved = pd.read_csv(directory/('validation_predictions.csv' if spec.stage=='mlp' else 'predictions_validation.csv'))
            score = cp['validation_primary_MAE'] if spec.stage=='jepa' else cp['validation_primary_score']
            original = predict_selected(spec,model,probe,val,scaler)
            original_check = verify_validation_forecasts(val,scaler,saved,original,score)
            repeated = predict_selected(spec,model,probe,val,scaler)
            if not np.array_equal(original,repeated): raise ValueError('Repeated historical evaluation must be deterministic')
            # Original supervised arrays provide a stronger bitwise identity check.
            standardized_exact = None
            if spec.stage!='jepa':
                from synth_v0.supervised_mlp import predict_standardized,prepare_inputs as mlp_inputs
                from synth_v0.supervised_attention import prepare_inputs as fusion_inputs
                from synth_v0.supervised_gru import prepare_daily_inputs
                inputs = mlp_inputs(val,spec.variant) if spec.stage=='mlp' else prepare_daily_inputs(val,spec.variant) if spec.stage=='gru' else fusion_inputs(val,spec.variant)
                std = predict_standardized(model,inputs,128)
                filename = 'validation_standardized_predictions.npy' if spec.stage=='mlp' else 'predictions_standardized_validation.npy'
                stored_std = np.load(directory/filename,allow_pickle=False)
                standardized_exact = bool(np.array_equal(std,stored_std))
                if not standardized_exact: raise ValueError('Historical supervised standardized arrays must reproduce bitwise')
            detail = {'model':spec.name,'seed':spec.seed,'checkpoint_path':str(directory/'best_checkpoint.pt'),
                'checkpoint_sha256':digest(directory/'best_checkpoint.pt'),'selected_epoch':cp['epoch'],
                'scaler_sha256':digest(roots['baselines']/'normalization.json'),
                'validation_manifest_sha256':digest(roots[spec.stage]/'validation_window_manifest.csv'),
                'config':cp['config'],'module_eval':all(not m.training for m in model.modules()),
                'dropout_disabled':all(not m.training for m in model.modules() if isinstance(m,torch.nn.Dropout)),
                'parameter_requires_grad_flags':flags,'historical_standardized_predictions_bitwise_exact':standardized_exact,
                'historical_repeated_raw_inference_bitwise_exact':True,'historical_guard':original_check}
            model.requires_grad_(False)
            frozen = predict_selected(spec,model,probe,val,scaler)
            saved_raw = saved[[f'prediction_{v}' for v in WELLNESS]].to_numpy(float)
            frozen_score = float((equal_athlete_mae(val.y_raw,frozen,val.athlete_id)/scaler.wellness_scale).mean())
            frozen_stats = difference_stats((frozen-scaler.wellness_mean)/scaler.wellness_scale,(saved_raw-scaler.wellness_mean)/scaler.wellness_scale)
            detail['blanket_frozen_control'] = {'standardized_prediction_difference':frozen_stats,
                'raw_prediction_difference':difference_stats(frozen,saved_raw),'saved_validation_MAE':score,
                'recomputed_validation_MAE':frozen_score,'metric_absolute_difference':abs(frozen_score-score),
                'metric_relative_difference':abs(frozen_score-score)/abs(score)}
            for name,p in model.named_parameters(): p.requires_grad_(flags[name])
            restored = predict_selected(spec,model,probe,val,scaler)
            if not np.array_equal(original,restored) or any(not torch.equal(value,before[name]) for name,value in model.state_dict().items()) or any(p.grad is not None for p in model.parameters()):
                raise ValueError('Flags intervention changed weights/gradients or failed reversibility')
            detail['weights_buffers_and_parameter_flags_restored_exactly'] = True
            details.append(detail)
            rows.append({'model':spec.name,'seed':spec.seed,**original_check['standardized_prediction_difference'],
                         'metric_absolute_difference':original_check['metric_absolute_difference'],
                         'historical_standardized_bitwise_exact':standardized_exact,
                         'frozen_max_difference':frozen_stats['max_absolute_difference'],
                         'frozen_mean_difference':frozen_stats['mean_absolute_difference'],
                         'frozen_metric_difference':abs(frozen_score-score)})
            if spec.name=='attention_both' and spec.seed==0:
                for label,frozen_flag,mkldnn in [('original_flags',False,True),('frozen_flags',True,True),('original_flags_repeat',False,True),
                                                ('original_no_mkldnn',False,False),('frozen_no_mkldnn',True,False)]:
                    for name,p in model.named_parameters(): p.requires_grad_(False if frozen_flag else flags[name])
                    # Only the diagnostic changes backend flags; final path remains original.
                    old_backend = torch.backends.mkldnn.enabled
                    try:
                        torch.backends.mkldnn.enabled = mkldnn
                        pred = predict_selected(spec,model,probe,val,scaler)
                    finally:
                        torch.backends.mkldnn.enabled = old_backend
                    newscore = float((equal_athlete_mae(val.y_raw,pred,val.athlete_id)/scaler.wellness_scale).mean())
                    controlled.append({'condition':label,'standardized':difference_stats((pred-scaler.wellness_mean)/scaler.wellness_scale,(saved_raw-scaler.wellness_mean)/scaler.wellness_scale),
                        'raw':difference_stats(pred,saved_raw),'saved_validation_MAE':score,'recomputed_validation_MAE':newscore,
                        'metric_absolute_difference':abs(newscore-score),'metric_relative_difference':abs(newscore-score)/abs(score)})
                captures = {}
                def hook_for(name):
                    def hook(module,args,output):
                        value = output[0] if isinstance(output,tuple) else output
                        captures.setdefault(name,[]).append(value.detach().numpy().copy())
                    return hook
                handles = [module.register_forward_hook(hook_for(name)) for name,module in model.named_modules()
                           if name and (not list(module.children()) or isinstance(module,torch.nn.MultiheadAttention))]
                for name,p in model.named_parameters(): p.requires_grad_(flags[name])
                predict_selected(spec,model,probe,val,scaler); original_capture = captures; captures = {}
                model.requires_grad_(False); predict_selected(spec,model,probe,val,scaler)
                for name,values in original_capture.items():
                    maximum = max(float(np.max(np.abs(a.astype(float)-b.astype(float)))) for a,b in zip(values,captures[name]))
                    if maximum: first_trace.append({'module':name,'type':type(dict(model.named_modules())[name]).__name__,'max_difference':maximum})
                for handle in handles: handle.remove()
                for frozen_flag in [False,True]:
                    for name,p in model.named_parameters(): p.requires_grad_(False if frozen_flag else flags[name])
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                        predict_selected(spec,model,probe,val,scaler)
                    operator_trace.append({'frozen_flags':frozen_flag,'operators':[{'name':event.key,'calls':event.count} for event in profiler.key_averages()
                        if any(word in event.key for word in ['attention','mkldnn','linear','addmm','gru'])]})
                for name,p in model.named_parameters(): p.requires_grad_(flags[name])
                if any(not torch.equal(value,before[name]) for name,value in model.state_dict().items()): raise ValueError('Diagnostic changed weights')
            print(f"validated {spec.name} seed={spec.seed}: historical standardized max={original_check['standardized_prediction_difference']['max_absolute_difference']:.3g}, forced-freeze max={frozen_stats['max_absolute_difference']:.3g}",flush=True)
        means,ridges = load_baselines(roots,scaler)
        old = pd.read_csv(roots['baselines']/'validation_predictions.csv')
        baselines = []
        for name,pred in baseline_predictions(val,means,ridges).items():
            frame = old.loc[old.model.eq(name)].reset_index(drop=True)
            delta = difference_stats(pred,frame[[f'prediction_{v}' for v in WELLNESS]].to_numpy(float))
            if list(frame.window_id)!=list(val.window_id) or delta['max_absolute_difference']>1e-12:
                raise ValueError('Saved baseline inference failed strict float64 identity check')
            baselines.append({'model':name,'raw_difference':delta})
    for name,root in roots.items():
        verify_hashes(root,proofs[name]['artifact_sha256'])
        verify_hashes(CODE,protocols[name].get('code_sha256',proofs[name].get('code_sha256',{})))
    write_json(out/'checkpoint_diagnostics.json',details)
    write_json(out/'controlled_conditions.json',controlled)
    write_json(out/'first_differing_layers.json',first_trace)
    write_json(out/'operator_trace.json',operator_trace)
    write_json(out/'baseline_validation.json',baselines)
    pd.DataFrame(rows).to_csv(out/'validation_comparisons.csv',index=False,lineterminator='\n')
    result = {'status':'resolved_validation_only','selected_neural_checkpoints_checked':len(details),
        'supervised_standardized_arrays_bitwise_exact':all(d['historical_standardized_predictions_bitwise_exact'] for d in details if d['historical_standardized_predictions_bitwise_exact'] is not None),
        'all_repeated_historical_predictions_bitwise_exact':True,'all_checkpoint_scaler_config_manifest_source_hashes_match':True,
        'maximum_resolved_raw_difference':max(d['historical_guard']['raw_prediction_difference']['max_absolute_difference'] for d in details),
        'maximum_resolved_metric_difference':max(d['historical_guard']['metric_absolute_difference'] for d in details),
        'baselines_checked':len(baselines),'test_scored':False,'test_input_tensors_materialized':False,
        'fitting_or_training_performed':False,'saved_outputs_or_states_modified':False,
        'locked_test_safe_to_run_subject_to_unchanged_preflight':True,
        'root_cause':'blanket requires_grad=False changed deterministic CPU float32 execution numerics; first differing captured operation is MultiheadAttention; retaining historical reload flags restores identity',
        'backend_mechanism_limit':'same named CPU flash SDPA/GRU operators in profiler; exact internal arithmetic branch not identified',
        'policy':POLICY,
        'code_sha256':{name:digest(CODE/name) for name in ['tools/diagnose_validation_reproducibility.py','synth_v0/numerical_reproducibility.py','synth_v0/locked_test.py','tests/test_numerical_reproducibility.py','tests/test_locked_test.py']}}
    write_json(out/'resolution.json',result)
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,default=Path('../analysis'))
    parser.add_argument('--out',type=Path,default=Path('../analysis/validation_reproducibility_h7'))
    args=parser.parse_args()
    run(args.analysis,args.out)
