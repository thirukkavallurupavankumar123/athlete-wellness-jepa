"""Execute only the six approved Stage-3A encoders and eighteen fixed probes."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from synth_v1.stage2.data import load_development
from synth_v1.stage2.models import parameter_counts
from synth_v1.stage2.probes import FrozenProbe,Stage2ProbeConfig,train_probe,predict_probe,CapacityMLP
from .config import REPO,REFERENCE,OUTPUT_ROOT,CONFIG_ROOT,VARIABLES,TRAINING,read_config
from .artifacts import verify_identities,source_hashes,check_identities,validate_output,write_json,require,sha256,install_access_guard
from .training import train_generalized,JEPATrainingConfig
from .replay import replay_encoder
from .evaluation import evaluate,write_report

def now():return datetime.now(timezone.utc).isoformat()

def save_forecasts(path,prediction,windows):
    frame=pd.DataFrame({'window_id':windows.window_id,'athlete_id':windows.athlete_id,'target_date':windows.target_date})
    for i,v in enumerate(VARIABLES):frame['truth_'+v]=windows.y_raw[:,i];frame['prediction_'+v]=prediction[:,i]
    frame.to_csv(path,index=False,lineterminator='\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUTPUT_ROOT/'run_001')
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    output=validate_output(args.output);cfg=read_config();identities=verify_identities();sources=source_hashes()
    output.mkdir(parents=True,exist_ok=False)
    environment={'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'pandas':pd.__version__}
    require(environment=={'python':'3.12.14','torch':'2.8.0+cpu','numpy':'2.3.5','pandas':'3.0.1'},'Pinned runtime changed')
    provenance={'started_utc':now(),'sources':sources,'environment':environment,'executable':sys.executable,
        'reference':str(REFERENCE),'settings':cfg,'device':'cpu','threads':1,'consumed_test_accessed':False,'jepa_fits':0,'mlp_fits':0}
    write_json(output/'provenance.json',provenance)
    try:
        env=dict(os.environ);env['SYNTH_STAGE3_FIXTURES']=str(output/'fixtures')
        tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_v1_stage3_covariance_*.py','-v'],
            cwd=REPO,env=env,text=True,capture_output=True)
        (output/'unit_tests.log').write_text(tests.stdout+tests.stderr,encoding='utf8')
        require(tests.returncode==0,'Stage-3A preflight tests failed: '+tests.stdout+tests.stderr)
        check_identities(identities);check_identities(sources)
        access=install_access_guard(identities,sources,output)
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        data,scaler=load_development();train,tm=data['train'];val,vm=data['validation']
        counts=parameter_counts(64);require(counts['online_trainable']==72896 and counts['frozen_target']==2656 and counts['total_including_target']==75552,'Parameter count differs')
        write_json(output/'parameter_counts.json',counts)
        for path in CONFIG_ROOT.glob('*.json'):(output/path.name).write_bytes(path.read_bytes())
        reference_records=[r for r in json.loads((REFERENCE/'checkpoint_manifest.json').read_text()) if r['dimension']==64]
        require(len(reference_records)==6,'Frozen reference matrix differs')
        fits=[];reference_checks=[]
        for record in reference_records:
            fits.extend(replay_encoder(REFERENCE,record,data,scaler,'reference',refit=True))
            reference_checks.append({'variant':record['variant'],'seed':record['seed'],'encoder_representations':'exact','ridge_refit':'exact','three_mlp_forecasts':'exact'})
            print(f"PREFLIGHT exact reference replay: {record['variant']} seed{record['seed']}",flush=True)
        write_json(output/'preflight.json',{'status':'passed','protected_hashes':identities,'reference_checks':reference_checks,
            'consumed_test_accessed':False,'tests':'passed'})
        print('ALL PREFLIGHT GATES PASSED; scientific fitting starts only after this line.',flush=True)
        if args.preflight_only:return
        records=[];diagnostics=[];audit_records=[]
        fingerprint=torch.load(REFERENCE/reference_records[0]['directory']/'best_checkpoint.pt',weights_only=True,map_location='cpu')['data_fingerprint']
        for variant in cfg['variants']:
            for seed in cfg['encoder_seeds']:
                directory=output/variant/f'encoder_seed_{seed}';checkpoint=directory/'best_checkpoint.pt'
                start=time.perf_counter()
                model,reps,ridge,history,diag,record=train_generalized(train,val,tm,vm,scaler.wellness_scale,checkpoint,seed,variant,fingerprint,
                    JEPATrainingConfig(**TRAINING),progress=lambda message:print(message,flush=True))
                record.update(dimension=64,condition='covariance',elapsed_seconds=time.perf_counter()-start,
                    directory=str(directory.relative_to(output)),checkpoint_sha256=sha256(checkpoint))
                for split,w in [('train',train),('validation',val)]:
                    np.savez_compressed(directory/f'representations_{split}.npz',**reps[split],window_id=w.window_id,athlete_id=w.athlete_id,
                        team=w.team,target_date=w.target_date,truth=w.y_raw)
                for row in diag:
                    require(not row['constant_screen'],'Constant representation; stop')
                    row.update(variant=variant,encoder_seed=seed,selected_checkpoint=row['epoch']==record['best_epoch'])
                    diagnostics.append(row)
                for item in history:item['actual_batch_sizes']=json.dumps(item['actual_batch_sizes'])
                pd.DataFrame(history).to_csv(directory/'training_history.csv',index=False)
                pred=ridge.predict(reps['validation']['prediction']);save_forecasts(directory/'predictions_validation_ridge.csv',pred,val)
                fits.append({'condition':'covariance','variant':variant,'encoder_seed':seed,'probe':'ridge','probe_seed':-1,'prediction':pred})
                records.append(record);write_json(output/'checkpoint_manifest.json',records)
                for path in sorted((directory/'audit_states').glob('epoch_*.pt')):
                    audit_records.append({'variant':variant,'encoder_seed':seed,'epoch':int(path.stem.split('_')[1]),'path':str(path.relative_to(output)),'sha256':sha256(path)})
                write_json(output/'audit_manifest.json',audit_records)
                provenance['jepa_fits']=len(records);write_json(output/'provenance.json',provenance)
                check_identities(identities);check_identities(sources)
                print(f"COMPLETED encoder {variant} seed{seed}: selected{record['best_epoch']} / ran{record['epochs_run']}; Ridge{record['validation_primary_MAE']:.9f}",flush=True)
        frame=pd.DataFrame(diagnostics)
        for name in ('raw_coordinate_std','normalized_coordinate_std','covariance_eigenvalues','raw_covariance_eigenvalues'):frame[name]=frame[name].apply(json.dumps)
        frame.to_csv(output/'latent_diagnostics.csv',index=False)
        for record in records:
            directory=output/record['directory'];ridge=FrozenProbe.load(directory/'selected_prediction_probe.npz')
            with np.load(directory/'representations_train.npz',allow_pickle=False) as z:tx=z['prediction'].copy()
            with np.load(directory/'representations_validation.npz',allow_pickle=False) as z:vx=z['prediction'].copy()
            tx=(tx.astype(float)-ridge.feature_mean)/ridge.feature_scale;vx=(vx.astype(float)-ridge.feature_mean)/ridge.feature_scale
            for seed in cfg['probe_seeds']:
                dest=directory/f'probe_seed_{seed}';dest.mkdir(exist_ok=False);start=time.perf_counter()
                mlp,selected,history=train_probe(tx,train.y_raw,train.athlete_id,vx,val.y_raw,val.athlete_id,
                    scaler.wellness_mean,scaler.wellness_scale,Stage2ProbeConfig(input_dim=64),seed)
                pred=predict_probe(mlp,vx,scaler.wellness_mean,scaler.wellness_scale)
                selected.update(dimension=64,variant=record['variant'],encoder_seed=record['seed'],encoder_epoch=record['best_epoch'],
                    encoder_checkpoint_sha256=record['checkpoint_sha256'],frozen_after_selection=True,feature_mean=ridge.feature_mean.tolist(),
                    feature_scale=ridge.feature_scale.tolist(),target_mean=scaler.wellness_mean.tolist(),target_scale=scaler.wellness_scale.tolist(),
                    elapsed_seconds=time.perf_counter()-start)
                torch.save(selected,dest/'selected_mlp.pt')
                loaded=torch.load(dest/'selected_mlp.pt',weights_only=True,map_location='cpu');restored=CapacityMLP(64)
                restored.load_state_dict(loaded['model_state']);restored.requires_grad_(False)
                require(np.array_equal(pred,predict_probe(restored,vx,scaler.wellness_mean,scaler.wellness_scale)),'MLP reload failure')
                save_forecasts(dest/'predictions_validation.csv',pred,val);pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
                write_json(dest/'metrics.json',{'selected_epoch':selected['epoch'],'epochs_run':len(history),'optimizer_steps_run':len(history)*92,
                    'validation_mae':selected['validation_score'],'elapsed_seconds':selected['elapsed_seconds']})
                fits.append({'condition':'covariance','variant':record['variant'],'encoder_seed':record['seed'],'probe':'mlp','probe_seed':seed,'prediction':pred})
                provenance['mlp_fits']+=1;write_json(output/'provenance.json',provenance)
                print(f"COMPLETED MLP {record['variant']} encoder{record['seed']} probe{seed}: MAE{selected['validation_score']:.9f}",flush=True)
        require(provenance['jepa_fits']==6 and provenance['mlp_fits']==18,'Scientific fit counts differ')
        completed=subprocess.run([sys.executable,'-B','-m','synth_v1.stage3_covariance.diagnostics','--output',str(output)],cwd=REPO,text=True,capture_output=True)
        (output/'offline_diagnostics.log').write_text(completed.stdout+completed.stderr,encoding='utf8')
        require(completed.returncode==0,'Offline diagnostics failed: '+completed.stderr)
        _,_,decision=evaluate(output,val,scaler,fits);write_report(output,decision)
        check_identities(identities);check_identities(sources)
        provenance.update(finished_training_utc=now(),protected_hashes_unchanged=True,source_hashes_unchanged=True,access_guard=access)
        write_json(output/'provenance.json',provenance)
        print('Scientific matrix completed. Independent verification and diagnostic review remain; no next experiment.',flush=True)
    except Exception as error:
        write_json(output/'FAILED.json',{'time_utc':now(),'error':repr(error),'jepa_fits_completed':provenance['jepa_fits'],'mlp_fits_completed':provenance['mlp_fits']})
        raise

if __name__=='__main__':main()
