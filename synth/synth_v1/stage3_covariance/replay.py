"""Saved checkpoint/forecast reconstruction shared by preflight and verification."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from synth_v0.supervised_attention import prepare_inputs
from synth_v1.stage2.training import reload_checkpoint as reload_reference
from synth_v1.stage2.losses import extract_representations
from synth_v1.stage2.probes import FrozenProbe,fit_probe,CapacityMLP,predict_probe
from synth_v1.stage2.evaluation import align_forecasts
from .training import reload_checkpoint
from .artifacts import require,sha256

def replay_encoder(root,record,data,scaler,condition,refit=True):
    train,tm=data['train'];val,vm=data['validation'];v,s=record['variant'],record['seed']
    directory=Path(root)/record['directory']
    require(sha256(directory/'best_checkpoint.pt')==record['checkpoint_sha256'],'Checkpoint identity differs')
    model,checkpoint=(reload_reference if condition=='reference' else reload_checkpoint)(directory/'best_checkpoint.pt',v)
    require(checkpoint['epoch']==record['best_epoch'] and checkpoint['seed']==s and checkpoint['dimension']==64,'Checkpoint metadata differs')
    if condition!='reference':require(checkpoint['covariance_coefficient']==.01,'Wrong scientific coefficient')
    require(sum(p.numel() for p in model.online_parameters())==72896 and sum(p.numel() for p in model.parameters())==75552,'Parameter count differs')
    representations={}
    for split in ('train','validation'):
        windows,_=data[split]
        replay=extract_representations(model,prepare_inputs(windows,v),windows.target_wellness,128)
        with np.load(directory/f'representations_{split}.npz',allow_pickle=False) as saved:
            for name in ('window_id','athlete_id','target_date'):require(np.array_equal(saved[name],getattr(windows,name)),'Representation keys differ')
            require(np.array_equal(saved['truth'],windows.y_raw),'Representation truth differs')
            for latent in ('context','prediction','target'):require(np.array_equal(replay[latent],saved[latent]),'Representation replay not exact')
        representations[split]=replay['prediction']
    ridge=FrozenProbe.load(directory/'selected_prediction_probe.npz')
    if refit:
        other=fit_probe(representations['train'],train,tm,representations['validation'],val,vm,scaler.wellness_scale)
        for field in vars(ridge):require(np.array_equal(getattr(ridge,field),getattr(other,field)),'Ridge parity failure: '+field)
    frame=pd.read_csv(directory/'predictions_validation_ridge.csv',float_precision='round_trip');pred=align_forecasts(frame,val)
    require(np.array_equal(pred,ridge.predict(representations['validation'])),'Ridge forecast replay differs')
    fits=[{'condition':condition,'variant':v,'encoder_seed':s,'probe':'ridge','probe_seed':-1,'prediction':pred}]
    history=pd.read_csv(directory/'training_history.csv',float_precision='round_trip');evaluated=history[history.validation_evaluated]
    selected=int(evaluated.loc[evaluated.validation_primary_MAE.idxmin(),'epoch'])
    require(selected==record['best_epoch'],'Encoder selection differs')
    require(len(history)==record['epochs_run'] and len(history)<=100 and (len(history)==100 or len(history)-selected==30),'Encoder stopping differs')
    require(evaluated.epoch.tolist()==list(range(5,len(history)+1,5)),'Evaluation cadence differs')
    require(record['optimizer_steps_run']==len(history)*92 and checkpoint['optimizer_steps']==selected*92,'Optimizer steps differ')
    vx=(representations['validation'].astype(float)-ridge.feature_mean)/ridge.feature_scale
    for p in (0,1,2):
        sub=directory/f'probe_seed_{p}';c=torch.load(sub/'selected_mlp.pt',weights_only=True,map_location='cpu')
        require(c['encoder_epoch']==selected and c['encoder_checkpoint_sha256']==record['checkpoint_sha256'] and c['probe_seed']==p and c['frozen_after_selection'],'MLP encoder identity differs')
        for name,expected in [('feature_mean',ridge.feature_mean),('feature_scale',ridge.feature_scale),('target_mean',scaler.wellness_mean),('target_scale',scaler.wellness_scale)]:
            require(np.array_equal(c[name],expected),'MLP scaler differs')
        mlp=CapacityMLP(64);mlp.load_state_dict(c['model_state']);mlp.requires_grad_(False)
        pred=align_forecasts(pd.read_csv(sub/'predictions_validation.csv',float_precision='round_trip'),val)
        require(np.array_equal(pred,predict_probe(mlp,vx,scaler.wellness_mean,scaler.wellness_scale)),'MLP replay not exact')
        h=pd.read_csv(sub/'history.csv',float_precision='round_trip')
        require(np.isfinite(h.select_dtypes('number')).all().all(),'Nonfinite MLP history')
        require(int(np.argmin(h.validation_equal_athlete_standardized_mae))+1==c['epoch'] and (len(h)==100 or len(h)-c['epoch']==15),'MLP selection/stopping differs')
        fits.append({'condition':condition,'variant':v,'encoder_seed':s,'probe':'mlp','probe_seed':p,'prediction':pred})
    return fits
