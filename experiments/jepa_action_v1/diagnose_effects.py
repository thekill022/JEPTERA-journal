"""Diagnose action-effect errors and select a stable readout using train groups only."""
import argparse,copy,hashlib,json,sys
from pathlib import Path
import numpy as np
from train_pilot import encode,effect
from audit_data import audit
from calibrate_readouts import fit_readout,metrics

def diagnose(features,targets,records,matrix):
    decoded=features@matrix
    errors=np.linalg.norm(decoded-targets,axis=-1)
    rows=[]
    for i,record in enumerate(records):
        for b,branch in enumerate(('forward','left','right')):
            rows.append(dict(file=record['file'],group=record['group'],family=record.get('family'),
                target_speed_mps=record.get('target_speed_mps'),branch=branch,
                final_error_m=float(errors[i,b,-1]),
                final_axis_error_m=(decoded-targets)[i,b,-1].tolist(),
                true_effect_m=targets[i,b,-1].tolist(),
                predicted_effect_m=decoded[i,b,-1].tolist()))
    singular=np.linalg.svd(features.reshape(-1,64),compute_uv=False)
    groups={}
    for field in ('family','target_speed_mps','branch'):
        groups[field]={}
        for key in {str(row[field]) for row in rows}:
            vals=[r['final_error_m'] for r in rows if str(r[field])==key]
            groups[field][key]=dict(count=len(vals),mean_m=float(np.mean(vals)),max_m=max(vals))
    return dict(worst_cases=sorted(rows,key=lambda r:r['final_error_m'],reverse=True)[:12],
                groups=groups,latent_contrast_singular_values=singular.tolist(),
                readout_norm=float(np.linalg.norm(matrix)),
                effective_rank_1pct=int((singular>singular[0]*.01).sum()))

def select_train_ridge(x,y,records):
    groups=np.array([r['group'] for r in records])
    unique=sorted(set(groups))
    if len(unique)<2:raise ValueError('Need separate training route groups for selection')
    results=[]
    for ridge in (.001,.01,.1,1.,10.):
        folds=[]
        for held in unique:
            train=groups!=held;valid=~train
            w=fit_readout(x[train].reshape(-1,64),y[train].reshape(-1,3),ridge)
            error=np.linalg.norm(x[valid]@w-y[valid],axis=-1)
            folds.append(dict(group=held,training_groups=[g for g in unique if g!=held],mean_m=float(error[:,:,-1].mean()),
                p95_m=float(np.quantile(error[:,:,-1],.95))))
        score=float(np.mean([f['p95_m'] for f in folds]))
        results.append(dict(ridge=ridge,mean_group_p95_m=score,folds=folds))
    best=min(results,key=lambda r:r['mean_group_p95_m'])
    return best['ridge'],results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--pilot',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Output exists')
    sys.path.insert(0,str(a.runtime.resolve()))
    import torch
    from agentic_uav.models.inference import load_pair,rollout,module_sha256
    torch.set_num_threads(2);audit_result=audit(a.data)
    manifest=json.loads((a.data/'manifest.json').read_text())
    artifacts=a.runtime/'agentic_uav/artifacts'
    models,_,sources=load_pair([artifacts/'corridors_v1_actual_seed42',artifacts/'corridors_v1_zero_seed42'])
    base=models[0].requires_grad_(False).eval()
    encoder=module_sha256(base.encoder)
    data=encode(a.data,manifest['records'],base)
    records={s:[r for r in manifest['records'] if r['split']==s] for s in data}
    a.output.mkdir()
    report=dict(scope='Development root-cause diagnosis; no fresh test; no deployment',
        dataset_sha256=audit_result['dataset_sha256'],
        selection='Five fixed ridge strengths; leave-one-training-route-group-out P95; validation excluded from selection',
        models={})
    for name in ('baseline','full_predictor','action_columns'):
        model=base;checkpoint_sha=sources[0]['sha256']
        if name!='baseline':
            path=a.pilot/(name+'.pt');checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest()
            payload=torch.load(path,map_location='cpu',weights_only=True)
            assert payload['source_sha256']==sources[0]['sha256']
            assert payload['dataset_sha256']==audit_result['dataset_sha256']
            model=copy.deepcopy(base);model.load_state_dict(payload['model'])
        assert module_sha256(model.encoder)==encoder
        samples={}
        with torch.no_grad():
            for split,(history,actions,target,positions) in data.items():
                predicted=rollout(model,history,actions,4)
                x=effect(predicted).numpy().astype(np.float64)
                y=effect(positions).numpy().astype(np.float64)
                samples[split]=(x,y)
                np.savez_compressed(a.output/(name+'_'+split+'.npz'),features=x,targets=y,
                    predicted_latents=predicted.numpy(),target_latents=target.numpy())
        x,y=samples['train']
        old=fit_readout(x.reshape(-1,64),y.reshape(-1,3),.001)
        ridge,cv=select_train_ridge(x,y,records['train'])
        stable=fit_readout(x.reshape(-1,64),y.reshape(-1,3),ridge).astype(np.float32)
        entry=dict(selected_ridge=ridge,train_group_cv=cv,
            before={s:metrics(old,*v) for s,v in samples.items()},
            after={s:metrics(stable,*v) for s,v in samples.items()},
            diagnosis={s:diagnose(*v,records[s],old) for s,v in samples.items()})
        report['models'][name]=entry
        np.savez_compressed(a.output/(name+'_stable_readout.npz'),matrix=stable,control_eligible=False,
            checkpoint_sha256=np.array(checkpoint_sha),dataset_sha256=np.array(audit_result['dataset_sha256']),
            ridge=ridge,selection=np.array('training_group_cv_only'))
        (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
        print(name,'ridge',ridge,'before',entry['before']['validation']['final_effect_error_m'],
            entry['before']['validation']['final_effect_p95_m'],'after',
            entry['after']['validation']['final_effect_error_m'],entry['after']['validation']['final_effect_p95_m'],flush=True)

if __name__=='__main__':main()

