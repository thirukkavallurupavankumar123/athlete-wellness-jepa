"""Run exactly the approved Stage-2 matrix after all immutable-reference gates."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from synth_v0.jepa_training import reload_checkpoint as reload_v0
from synth_v0.jepa_attention import extract_representations as extract_v0
from synth_v0.supervised_attention import prepare_inputs
from synth_v1.stage1_probe import FrozenLatentMLP,predict_probe as predict_stage1
from .config import REPO,CONFIG_ROOT,OUTPUT_ROOT,JEPA_ROOT,STAGE1_ROOT,VARIABLES,TRAINING,read_config
from .artifacts import (verify_identities,source_hashes,check_identities,validate_output,write_json,
                        require,sha256,install_access_guard)
from .data import load_development
from .models import parameter_counts
from .training import train_reference,train_generalized,JEPATrainingConfig
from .probes import FrozenProbe,Stage2ProbeConfig,train_probe,predict_probe,CapacityMLP
from .evaluation import historical_references,align_forecasts,evaluate,write_report


def now():return datetime.now(timezone.utc).isoformat()


def saved_representations(path,reps,windows):
    np.savez_compressed(path,**reps,window_id=windows.window_id,athlete_id=windows.athlete_id,
                        team=windows.team,target_date=windows.target_date,truth=windows.y_raw)


def save_forecasts(path,prediction,windows):
    frame=pd.DataFrame({'window_id':windows.window_id,'athlete_id':windows.athlete_id,'target_date':windows.target_date})
    for i,v in enumerate(VARIABLES):frame['truth_'+v]=windows.y_raw[:,i];frame['prediction_'+v]=prediction[:,i]
    frame.to_csv(path,index=False,lineterminator='\n')


def historical_replay(data,scaler,stage1_config):
    checks=[]
    for record in stage1_config['identity']['records']:
        model,ckpt=reload_v0(record['checkpoint_path'],record['variant'])
        require(ckpt['epoch']==record['epoch'],'Historical selected epoch changed')
        cached={}
        for split in ('train','validation'):
            windows,_=data[split]
            reps=extract_v0(model,prepare_inputs(windows,record['variant']),windows.target_wellness,128)
            item=next(x for x in record['representations'] if x['split']==split)
            with np.load(item['path'],allow_pickle=False) as z:
                for latent in ('prediction','context','target'):
                    require(np.array_equal(reps[latent],z[latent]),f'Historical neural replay mismatch: {record["variant"]}/{record["seed"]}/{split}/{latent}')
            cached[split]=reps['prediction']
        with np.load(record['ridge']['path'],allow_pickle=False) as z:
            mean,scale=z['feature_mean'].copy(),z['feature_scale'].copy()
        x=(cached['validation'].astype(float)-mean)/scale
        for p in (0,1,2):
            directory=STAGE1_ROOT/record['variant']/f"encoder_seed_{record['seed']}"/f'probe_seed_{p}'
            selected=torch.load(directory/'selected_mlp.pt',weights_only=True,map_location='cpu')
            mlp=FrozenLatentMLP();mlp.load_state_dict(selected['model_state']);mlp.requires_grad_(False)
            pred=predict_stage1(mlp,x,scaler.wellness_mean,scaler.wellness_scale)
            frame=pd.read_csv(directory/'predictions_validation.csv',float_precision='round_trip')
            require(np.array_equal(pred,align_forecasts(frame,data['validation'][0])),'Stage-1 MLP historical replay mismatch')
        checks.append({'variant':record['variant'],'seed':record['seed'],'neural_train_validation_replay':'exact','stage1_three_mlp_replays':'exact'})
        print(f"PREFLIGHT historical replay exact: {record['variant']} seed={record['seed']}",flush=True)
    return checks


def verify_fresh16(model,reps,record,old):
    checkpoint=torch.load(old['checkpoint_path'],weights_only=True,map_location='cpu')
    require(record['best_epoch']==old['epoch'] and abs(record['validation_primary_MAE']-old['selected_score'])<1e-12,'Fresh 16D selection differs from historical V0')
    for name,value in model.state_dict().items():
        require(torch.equal(value,checkpoint['model_state'][name]),f'Fresh 16D state differs: {name}')
    for split in ('train','validation'):
        path=next(x['path'] for x in old['representations'] if x['split']==split)
        with np.load(path,allow_pickle=False) as z:
            for latent in reps[split]:require(np.array_equal(reps[split][latent],z[latent]),'Fresh 16D representations differ')
    return 'exact selected model state and all train/validation representations'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT_ROOT/'run_001')
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args();output=validate_output(args.output)
    matrix=read_config();registry,old_config=verify_identities();sources=source_hashes()
    environment={'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'pandas':pd.__version__}
    require(environment=={'python':'3.12.14','torch':'2.8.0+cpu','numpy':'2.3.5','pandas':'3.0.1'},'Historical runtime changed; stop for diagnosis')
    tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_v1_stage2_*.py','-v'],
        cwd=REPO,text=True,capture_output=True)
    require(tests.returncode==0,'Stage-2 unit/parity tests failed:\n'+tests.stdout+tests.stderr)
    check_identities(registry);check_identities(sources)
    output.mkdir(parents=True,exist_ok=False)
    (output/'unit_tests.log').write_text(tests.stdout+tests.stderr,encoding='utf8')
    access=install_access_guard(registry,sources,output)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data,scaler=load_development();references=historical_references(data['validation'][0])
    counts={str(d):parameter_counts(d) for d in (16,64)}
    require(counts['16']['online_trainable']==5632 and counts['64']['online_trainable']==72896,'Parameter count mismatch')
    replay=historical_replay(data,scaler,old_config)
    write_json(output/'preflight.json',{'status':'passed','protected_input_hashes':registry,'historical_replay':replay,
        'unit_and_controlled_parity_tests':'passed','consumed_test_accessed':False})
    write_json(output/'parameter_counts.json',counts)
    for p in sorted(CONFIG_ROOT.glob('stage2_*.json')):(output/p.name).write_bytes(p.read_bytes())
    provenance={'started_utc':now(),'environment':environment,'executable':sys.executable,'platform':platform.platform(),
        'sources':sources,'device':'cpu','threads':1,'deterministic_algorithms':True,'consumed_test_accessed':False,
        'matrix':matrix,'historical_sources_unchanged':True,'stage1_unchanged':True}
    write_json(output/'provenance.json',provenance)
    print('ALL PREFLIGHT GATES PASSED; no scientific training before this point.',flush=True)
    if args.preflight_only:return
    train,tm=data['train'];val,vm=data['validation'];fits=[];records=[];diagnostics=[]
    baseline_protocol=json.loads((JEPA_ROOT/'protocol.json').read_text())
    fingerprint=baseline_protocol['data_fingerprint']
    for d in (16,64):
        for variant in matrix['variants']:
            for seed in matrix['encoder_seeds']:
                directory=output/f'd{d}'/variant/f'encoder_seed_{seed}'
                checkpoint=directory/'best_checkpoint.pt'
                runner=train_reference if d==16 else train_generalized
                started=time.perf_counter()
                result=runner(train,val,tm,vm,scaler.wellness_scale,checkpoint,seed,variant,fingerprint,
                    JEPATrainingConfig(**TRAINING),progress=lambda msg:print(f'D={d} {msg}',flush=True))
                model,reps,probe,history,diag,record=result
                record.update(dimension=d,elapsed_seconds=time.perf_counter()-started,directory=str(directory.relative_to(output)))
                if d==16:
                    old=next(r for r in old_config['identity']['records'] if r['variant']==variant and r['seed']==seed)
                    record['historical_parity']=verify_fresh16(model,reps,record,old)
                for split,w in [('train',train),('validation',val)]:saved_representations(directory/f'representations_{split}.npz',reps[split],w)
                for row in diag:
                    require(not row['constant_screen'],'Constant representation diagnostic; stop experiment')
                    row.update(dimension=d,variant=variant,encoder_seed=seed,selected_checkpoint=row['epoch']==record['best_epoch'])
                    row.setdefault('effective_rank_fraction',row['centered_effective_rank']/d)
                    diagnostics.append(row)
                pd.DataFrame(history).to_csv(directory/'training_history.csv',index=False,lineterminator='\n')
                pred=probe.predict(reps['validation']['prediction']);save_forecasts(directory/'predictions_validation_ridge.csv',pred,val)
                record['checkpoint_sha256']=sha256(checkpoint);records.append(record)
                fits.append({'dimension':d,'variant':variant,'encoder_seed':seed,'probe':'ridge','probe_seed':-1,
                    'selected_epoch':record['best_epoch'],'directory':str(directory.relative_to(output)),'prediction':pred})
                write_json(output/'checkpoint_manifest.json',records)
                check_identities(registry);check_identities(sources)
                print(f"COMPLETED JEPA D={d} {variant} seed={seed}: best={record['best_epoch']}, MAE={record['validation_primary_MAE']:.9f}",flush=True)
    diagnostic_frame=pd.DataFrame(diagnostics)
    for name in ('raw_coordinate_std','normalized_coordinate_std','covariance_eigenvalues','raw_covariance_eigenvalues'):
        diagnostic_frame[name]=diagnostic_frame[name].apply(json.dumps)
    diagnostic_frame.to_csv(output/'latent_diagnostics.csv',index=False,lineterminator='\n')
    for record in records:
        d,variant,seed=record['dimension'],record['variant'],record['seed'];directory=output/record['directory']
        with np.load(directory/'representations_train.npz',allow_pickle=False) as z:tx=z['prediction'].copy()
        with np.load(directory/'representations_validation.npz',allow_pickle=False) as z:vx=z['prediction'].copy()
        ridge=FrozenProbe.load(directory/'selected_prediction_probe.npz')
        tx=(tx.astype(float)-ridge.feature_mean)/ridge.feature_scale;vx=(vx.astype(float)-ridge.feature_mean)/ridge.feature_scale
        for p in matrix['probe_seeds']:
            destination=directory/f'probe_seed_{p}';destination.mkdir(exist_ok=False)
            start=time.perf_counter()
            mlp,selected,history=train_probe(tx,train.y_raw,train.athlete_id,vx,val.y_raw,val.athlete_id,
                scaler.wellness_mean,scaler.wellness_scale,Stage2ProbeConfig(input_dim=d),p)
            pred=predict_probe(mlp,vx,scaler.wellness_mean,scaler.wellness_scale)
            selected.update(dimension=d,variant=variant,encoder_seed=seed,encoder_epoch=record['best_epoch'],
                encoder_checkpoint_sha256=record['checkpoint_sha256'],frozen_after_selection=True,
                feature_mean=ridge.feature_mean.tolist(),feature_scale=ridge.feature_scale.tolist(),
                target_mean=scaler.wellness_mean.tolist(),target_scale=scaler.wellness_scale.tolist(),elapsed_seconds=time.perf_counter()-start)
            torch.save(selected,destination/'selected_mlp.pt')
            loaded=torch.load(destination/'selected_mlp.pt',weights_only=True,map_location='cpu')
            reload=CapacityMLP(d);reload.load_state_dict(loaded['model_state']);reload.requires_grad_(False)
            require(np.array_equal(pred,predict_probe(reload,vx,scaler.wellness_mean,scaler.wellness_scale)),'MLP reload mismatch')
            if d==16:
                old_frame=pd.read_csv(STAGE1_ROOT/variant/f'encoder_seed_{seed}'/f'probe_seed_{p}'/'predictions_validation.csv',float_precision='round_trip')
                require(np.array_equal(pred,align_forecasts(old_frame,val)),'Fresh 16D MLP differs from Stage 1')
            save_forecasts(destination/'predictions_validation.csv',pred,val)
            pd.DataFrame(history).to_csv(destination/'history.csv',index=False,lineterminator='\n')
            info={'dimension':d,'variant':variant,'encoder_seed':seed,'probe':'mlp','probe_seed':p,'selected_epoch':selected['epoch'],
                  'directory':str(destination.relative_to(output))}
            write_json(destination/'metrics.json',{**info,'validation_primary_mae':selected['validation_score'],'epochs_run':len(history)})
            fits.append({**info,'prediction':pred})
            print(f"COMPLETED MLP D={d} {variant} encoder={seed} probe={p}: epoch={selected['epoch']}, MAE={selected['validation_score']:.9f}",flush=True)
    scores,comparisons,promotion=evaluate(output,val,scaler,fits,references)
    write_report(output,scores,comparisons,promotion,records)
    check_identities(registry);check_identities(sources)
    provenance.update(finished_training_utc=now(),jepa_fits=12,mlp_fits=36,input_hashes_unchanged=True,source_hashes_unchanged=True,access_guard=access)
    write_json(output/'provenance.json',provenance)
    print(f'Stage-2 training complete: {output}. Independent verification and diagnostic review remain; do not start Stage 3.',flush=True)


if __name__=='__main__':main()
