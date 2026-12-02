"""Train-only readout calibration for baseline and two frozen JEPA pilot predictors."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from audit_data import audit
from train_pilot import encode, effect

def fit_readout(features, displacement, ridge=1e-3):
    x=np.asarray(features,dtype=np.float64)
    y=np.asarray(displacement,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=64 or y.shape!=(len(x),3) or len(x)<2:
        raise ValueError('Expected at least two [64] latent contrasts and [3] physical targets')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(ridge) or ridge<=0:
        raise ValueError('Invalid fitting values')
    # Signed pairs match the prior calibrator and enforce a zero-intercept contrast map.
    x=np.concatenate((x,-x));y=np.concatenate((y,-y))
    scale=x.std(0);scale=np.where(scale<1e-8,1.,scale)
    normalized=x/scale
    weights=np.linalg.solve(normalized.T@normalized/len(x)+ridge*np.eye(64),
                            normalized.T@y/len(x))
    matrix=weights/scale[:,None]
    if not np.isfinite(matrix).all():raise ValueError('Nonfinite readout')
    return matrix

def metrics(matrix,features,targets):
    predicted=features@matrix
    errors=np.linalg.norm(predicted-targets,axis=-1)
    zero=np.linalg.norm(targets,axis=-1)
    mse=np.square(predicted-targets).mean()
    baseline=np.square(targets).mean()
    return dict(contexts=len(features),non_brake_branches=3,
        mean_effect_error_m_by_horizon=errors.mean((0,1)).tolist(),
        final_effect_error_m=float(errors[:,:,-1].mean()),
        final_effect_p95_m=float(np.quantile(errors[:,:,-1],.95)),
        zero_effect_error_m_by_horizon=zero.mean((0,1)).tolist(),
        skill_vs_zero_effect_mse=1-float(mse/baseline) if baseline>1e-12 else None,
        context_final_error_m=errors[:,:,-1].mean(1).tolist())

def self_check():
    rng=np.random.default_rng(41)
    x=rng.normal(size=(240,64));true=rng.normal(size=(64,3));y=x@true
    w=fit_readout(x,y,1e-8)
    assert np.max(np.abs(x@w-y))<1e-5
    assert np.array_equal(np.zeros((2,64))@w,np.zeros((2,3)))
    assert np.allclose(fit_readout(-x,-y,1e-8),w)
    for bad in (np.full((4,64),np.nan),np.zeros((4,63))):
        try:fit_readout(bad,np.zeros((4,3)))
        except ValueError:pass
        else:raise AssertionError('Invalid fitting data accepted')
    assert np.array_equal(fit_readout(np.zeros((4,64)),np.zeros((4,3))),np.zeros((64,3)))
    print('Ridge recovery, signed contrast, zero input and invalid data checks passed')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path)
    p.add_argument('--data',type=Path)
    p.add_argument('--pilot',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--self-check',action='store_true')
    args=p.parse_args()
    self_check()
    if args.self_check:return
    if any(getattr(args,k) is None for k in ('runtime','data','pilot','output')):
        p.error('--runtime, --data, --pilot, --output required')
    if args.output.exists():p.error('Output already exists')
    sys.path.insert(0,str(args.runtime.resolve()))
    import torch
    from agentic_uav.models.inference import load_pair,rollout,module_sha256
    torch.set_num_threads(2)
    checked=audit(args.data)
    artifacts=args.runtime/'agentic_uav/artifacts'
    pair=[artifacts/'corridors_v1_actual_seed42',artifacts/'corridors_v1_zero_seed42']
    models,_,sources=load_pair(pair)
    baseline=models[0].requires_grad_(False).eval()
    encoder_hash=module_sha256(baseline.encoder)
    manifest=json.loads((args.data/'manifest.json').read_text())
    pilot_report=json.loads((args.pilot/'report.json').read_text())
    if pilot_report['audit']['dataset_sha256']!=checked['dataset_sha256']:
        raise ValueError('Pilot and calibration datasets differ')
    if pilot_report['sources'][0]['sha256']!=sources[0]['sha256']:
        raise ValueError('Pilot and baseline checkpoint differ')
    data=encode(args.data,manifest['records'],baseline)
    readout=artifacts/'joint_action_ramps_seed42/original_recalibrated_readout.npz'
    with np.load(readout,allow_pickle=False) as z:
        if str(z['checkpoint_sha256'])!=sources[0]['sha256']:raise ValueError('Readout identity mismatch')
        old_matrix=z['matrix'].astype(np.float64)
        old_dataset=str(z['dataset_sha256'])
    report=dict(experiment='jepa_action_v1_train_only_readout',control_eligible=False,
        ridge=.001,fit_split='train',encoder_sha256=encoder_hash,
        dataset_sha256=checked['dataset_sha256'],
        original_readout_dataset_sha256=old_dataset,
        existing_readout_used_same_dataset=old_dataset==checked['dataset_sha256'],
        training_contexts=checked['split_counts']['train'],
        validation_contexts=checked['split_counts']['validation'],
        train_groups=checked['independent_groups']['train'],
        validation_groups=checked['independent_groups']['validation'],
        validation_is_development_only=True,checkpoint_selection='fixed pilot checkpoints; no selection or ridge tuning',
        method='One 64x3 signed, standardized, zero-intercept ridge matrix per predictor; all four horizons; brake sibling reference',
        models={},limitations=[
          'Existing validation has been inspected in earlier development; no fresh test.',
          'Contexts and sibling/horizon targets are correlated; only two training route groups and one validation group.',
          'Branch-effect error is not absolute trajectory error, collision probability or navigation success.',
          'Recalibrated readouts are research artifacts; not installed into the planner.'])
    args.output.mkdir(parents=True)
    for name in ('baseline','full_predictor','action_columns'):
        model=baseline
        checkpoint_sha=sources[0]['sha256']
        if name!='baseline':
            model=copy.deepcopy(baseline)
            path=args.pilot/(name+'.pt')
            checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest()
            payload=torch.load(path,map_location='cpu',weights_only=True)
            if (payload.get('format')!='jepa_journal_pilot_v1' or payload.get('mode')!=name
                or payload.get('source_sha256')!=sources[0]['sha256']
                or payload.get('dataset_sha256')!=checked['dataset_sha256']):
                raise ValueError('Unexpected pilot identity')
            model.load_state_dict(payload['model'],strict=True)
        if module_sha256(model.encoder)!=encoder_hash:raise ValueError('Encoder differs')
        samples={}
        with torch.no_grad():
            for split,(history,actions,target,positions) in data.items():
                samples[split]=(effect(rollout(model,history,actions,4)).numpy().astype(np.float64),
                                effect(positions).numpy().astype(np.float64))
        # Only the training split is passed to the fitting function.
        x,y=samples['train']
        matrix=fit_readout(x.reshape(-1,64),y.reshape(-1,3)).astype(np.float32)
        entry=dict(checkpoint_sha256=checkpoint_sha,readout_frobenius_norm=float(np.linalg.norm(matrix)),
            fixed_readout={s:metrics(old_matrix,*v) for s,v in samples.items()},
            recalibrated_readout={s:metrics(matrix,*v) for s,v in samples.items()})
        for split in samples:
            before=entry['fixed_readout'][split]['final_effect_error_m']
            after=entry['recalibrated_readout'][split]['final_effect_error_m']
            entry['recalibrated_readout'][split]['relative_change_from_fixed_percent']=100*(after-before)/before if before else None
        np.savez_compressed(args.output/(name+'_readout.npz'),matrix=matrix,
            format=np.array('jepa_research_readout_v1'),control_eligible=False,
            checkpoint_sha256=np.array(checkpoint_sha),dataset_sha256=np.array(checked['dataset_sha256']),
            fit_split=np.array('train'),ridge=.001,prediction_dt=.2,horizon_steps=4)
        report['models'][name]=entry
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
        print(name,'validation fixed/recalibrated FDE:',entry['fixed_readout']['validation']['final_effect_error_m'],
              entry['recalibrated_readout']['validation']['final_effect_error_m'],flush=True)
    print('Finished train-only readout comparison; no deployment')

if __name__=='__main__':main()

