"""Offline full-split and fixed-training-batch diagnostics; never optimizes."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from synth_v0.calendar_baselines import athlete_weights
from synth_v0.supervised_attention import prepare_inputs
from synth_v1.stage2.models import build_model
from synth_v1.stage2.losses import latent_diagnostics
from synth_v1.stage2.data import load_development
from .losses import training_loss
from .config import REFERENCE
from .artifacts import verify_identities,source_hashes,check_identities,install_access_guard,validate_output,write_json,require,sha256

def representation_statistics(values):
    x=np.asarray(values,dtype=np.float64)
    stats=latent_diagnostics(x)
    q=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    centered=q-q.mean(0,keepdims=True)
    c=(8*centered).T@(8*centered)/(len(q)-1)
    mse=float(np.square(c[~np.eye(64,dtype=bool)]).mean())
    stats.update(covariance_mse_sample_scaled=mse,covariance_rms_sample_scaled=float(np.sqrt(mse)),
        normalized_covariance_trace_population=float(np.square(centered).sum()/len(q)),
        scaled_covariance_trace_sample=float(np.trace(c)),covariance_correction=1,covariance_scale=8.)
    return stats

def gradient_statistics(model,history,future,weights):
    model.eval()
    _,parts=training_loss(model,history,future,weights)
    base=parts['alignment']+parts['prediction_variance']+parts['online_future_variance']
    parameters=list(model.online_parameters())
    a=torch.autograd.grad(base,parameters,retain_graph=True,allow_unused=True)
    b=torch.autograd.grad(parts['weighted_covariance'],parameters,allow_unused=True)
    flatten=lambda gradients:torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(parameters,gradients)]).double()
    aa,bb=flatten(a),flatten(b)
    require(torch.isfinite(aa).all() and torch.isfinite(bb).all(),'Nonfinite offline gradient')
    na,nb=float(aa.norm()),float(bb.norm())
    require(all(p.grad is None for p in model.parameters()),'Offline autograd populated .grad')
    return {'base_gradient_norm':na,'weighted_covariance_gradient_norm':nb,
        'norm_ratio':nb/na if na and nb else None,'gradient_cosine':float(torch.dot(aa,bb)/(na*nb)) if na and nb else None,
        'base_loss':float(base.detach()),'raw_covariance_loss':float(parts['covariance'].detach()),
        'weighted_covariance_loss':float(parts['weighted_covariance'].detach()),
        'diagnostic':'first128_training_rows_eval_mode_no_updates'}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    out=validate_output(args.output,new=False)
    require(not (out/'diagnostics_status.json').exists(),'Offline diagnostics already complete')
    identities=verify_identities();sources=source_hashes()
    provenance=json.loads((out/'provenance.json').read_text());require(sources==provenance['sources'],'Stage-3A source changed')
    access=install_access_guard(identities,sources,out)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data,scaler=load_development();train,_=data['train']
    records=json.loads((out/'checkpoint_manifest.json').read_text());require(len(records)==6,'Incomplete encoder matrix')
    reference_records=[r for r in json.loads((REFERENCE/'checkpoint_manifest.json').read_text()) if r['dimension']==64]
    rows=[];gradients=[]
    for condition,base,items in [('reference',REFERENCE,reference_records),('covariance',out,records)]:
        for r in items:
            directory=base/r['directory']
            for split in ('train','validation'):
                windows,_=data[split]
                with np.load(directory/f'representations_{split}.npz',allow_pickle=False) as z:
                    require(np.array_equal(z['window_id'],windows.window_id),'Diagnostic keys differ')
                    for latent in ('prediction','context','target'):
                        stats=representation_statistics(z[latent]);require(not stats['constant_screen'],'Constant representation')
                        rows.append({'condition':condition,'variant':r['variant'],'encoder_seed':r['seed'],'selected_epoch':r['best_epoch'],
                            'split':split,'latent':latent,**stats})
    write_json(out/'representation_diagnostics.json',rows)
    csvrows=[]
    for row in rows:csvrows.append({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()})
    pd.DataFrame(csvrows).to_csv(out/'representation_diagnostics.csv',index=False)
    snapshots=json.loads((out/'audit_manifest.json').read_text())
    for record in records:
        x=torch.as_tensor(prepare_inputs(train,record['variant'])[:128]);y=torch.as_tensor(train.target_wellness[:128],dtype=torch.float32)
        weights=torch.as_tensor(athlete_weights(train.athlete_id)[:128],dtype=torch.float32)
        selected=[a for a in snapshots if a['variant']==record['variant'] and a['encoder_seed']==record['seed']]
        require(len(selected)==record['evaluations_run'],'Audit snapshot count differs')
        for audit in selected:
            path=out/audit['path'];require(sha256(path)==audit['sha256'],'Audit snapshot identity changed')
            model=build_model(64,record['variant']);model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            gradients.append({'variant':record['variant'],'encoder_seed':record['seed'],'epoch':audit['epoch'],**gradient_statistics(model,x,y,weights)})
        print(f"Offline gradients complete: {record['variant']} seed{record['seed']}",flush=True)
    pd.DataFrame(gradients).to_csv(out/'gradient_diagnostics.csv',index=False)
    check_identities(identities);check_identities(sources)
    write_json(out/'diagnostics_status.json',{'status':'passed','representation_rows':len(rows),'gradient_rows':len(gradients),
        'fixed_training_window_ids':train.window_id[:128].tolist(),'consumed_test_accessed':False,'access_guard':access})

if __name__=='__main__':main()
