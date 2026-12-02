"""Offline predictor pilot; never deploys weights into the planner."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from audit_data import audit, BRANCHES

def effect(values):
    # Rows remain context-major, then forward/brake/left/right.
    grouped=values.reshape(-1,4,*values.shape[1:])
    return grouped[:,[0,2,3]]-grouped[:,1:2]

def action_columns(width, context=8, latent=64):
    if width!=context*(latent+4):
        raise ValueError('Unexpected predictor input width')
    return np.tile(np.arange(latent+4)>=latent,context)

def encode(root, records, model):
    import torch
    from agentic_uav.models.inference import make_episode, align_voxel_crop
    splits={split:[] for split in sorted({r['split'] for r in records})}
    physical={split:[] for split in splits}
    with torch.inference_mode():
        for record in records:
            with np.load(root/record['file'],allow_pickle=False) as z:
                for name in BRANCHES:
                    states=np.concatenate((z['context_states'],z[name+'_states']))
                    grids=np.concatenate((z['context_voxels'],z[name+'_voxels']))
                    origins=np.concatenate((z['context_origins'],z[name+'_origins']))
                    commands=np.concatenate((z['past_actions'],z[name+'_actions'])).astype(np.float32)
                    episode=make_episode([dict(state=s,grid=g,origin=o) for s,g,o in zip(states,grids,origins)],commands,z['nominal_goal'])
                    anchor=origins[7]
                    aligned=np.stack([align_voxel_crop(g,o,anchor) for g,o in zip(grids,origins)])
                    features=episode['features'].copy()
                    features[:,-3:]=(features[:,-3:]+origins-anchor)/[20,20,10]
                    voxels=np.stack((aligned==2,aligned!=0),axis=1).astype(np.float32)
                    latent=model.encoder(torch.from_numpy(voxels),torch.from_numpy(features))
                    if not torch.isfinite(latent).all():raise ValueError('Nonfinite encoder output')
                    splits[record['split']].append((latent[:8].clone(),torch.from_numpy(commands),latent[8:].clone()))
                    physical[record['split']].append(torch.from_numpy(states[8:,:3].astype(np.float32)))
    return {s:(*(torch.stack([r[i] for r in rows]).clone() for i in range(3)),
                torch.stack(physical[s]).clone()) for s,rows in splits.items()}

def evaluate(model,data,matrix):
    import torch
    from agentic_uav.models.inference import rollout
    with torch.no_grad():
        history,actions,target,positions=data
        predicted=rollout(model,history,actions,4)
        delta=effect(predicted);truth=effect(target)
        physical=effect(positions)
        decoded=delta@matrix
        error=(decoded-physical).norm(dim=-1)
        zero_error=physical.norm(dim=-1)
        return dict(rollout_l1=float((predicted-target).abs().mean()),
            final_latent_l1=float((predicted[:,-1]-target[:,-1]).abs().mean()),
            branch_effect_l1=float((delta-truth).abs().mean()),
            zero_effect_l1=float(truth.abs().mean()),
            action_effect_skill=1-float((delta-truth).abs().mean()/truth.abs().mean().clamp_min(1e-12)),
            physical_effect_error_m_by_horizon=error.mean((0,1)).tolist(),
            zero_effect_error_m_by_horizon=zero_error.mean((0,1)).tolist(),
            physical_effect_fde_m=float(error[:,:,-1].mean()),
            readout='Frozen baseline readout; no validation-set recalibration')

def train(base,data,mode,updates,rate):
    import torch
    from agentic_uav.models.inference import rollout
    model=copy.deepcopy(base)
    model.requires_grad_(False)
    first=model.predictor[0]
    if mode=='action_columns':
        first.weight.requires_grad_(True)
        mask=torch.from_numpy(action_columns(first.in_features)).to(first.weight)
        first.weight.register_hook(lambda gradient:gradient*mask[None])
    elif mode=='full_predictor':
        model.predictor.requires_grad_(True)
    else:raise ValueError('Unknown pilot mode')
    initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(parameters,lr=rate)
    history,actions,target,_=data
    losses=[]
    for step in range(updates):
        optimizer.zero_grad()
        prediction=rollout(model,history,actions,4)
        rollout_loss=(prediction-target).abs().mean()
        contrast_loss=(effect(prediction)-effect(target)).abs().mean()
        loss=rollout_loss+contrast_loss
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(dict(update=step+1,rollout=float(rollout_loss.detach()),effect=float(contrast_loss.detach())))
    for key,value in model.state_dict().items():
        if key.startswith('encoder.') and not torch.equal(value,initial[key]):
            raise ValueError('Encoder changed')
        if mode=='action_columns':
            if key=='predictor.0.weight':
                unchanged=~torch.from_numpy(action_columns(first.in_features))
                if not torch.equal(value[:,unchanged],initial[key][:,unchanged]):raise ValueError('Context weights changed')
            elif not torch.equal(value,initial[key]):raise ValueError('Non-action parameter changed')
    return model,losses

def self_check():
    import torch
    from agentic_uav.models.voxel_jepa import VoxelJEPA
    mask=action_columns(544)
    assert mask.sum()==32 and not mask[:64].any() and mask[64:68].all()
    x=torch.arange(8*4*2,dtype=torch.float32).reshape(8,4,2)
    assert effect(x).shape==(2,3,4,2)
    assert torch.equal(effect(x)[0,0],x[0]-x[1])
    assert torch.equal(effect(x)[1,2],x[7]-x[5])
    torch.manual_seed(42)
    model=VoxelJEPA();model.residual=True;model.requires_grad_(False)
    history=torch.randn(8,8,64);actions=torch.randn(8,11,4)
    from agentic_uav.models.inference import rollout
    with torch.no_grad():target=rollout(model,history,actions,4)+.1
    trained,_=train(model,(history,actions,target,torch.zeros(8,4,3)),'action_columns',2,1e-4)
    assert not torch.equal(trained.predictor[0].weight,model.predictor[0].weight)
    print('Sibling effects and action-only weight update invariants passed')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--data',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--self-check',action='store_true')
    args=p.parse_args()
    sys.path.insert(0,str(args.runtime.resolve()))
    import torch
    torch.set_num_threads(2);torch.manual_seed(42)
    if args.self_check:self_check();return
    if not args.data or not args.output:p.error('--data and --output required')
    if args.output.exists():p.error('Output exists; do not overwrite a pilot')
    check=audit(args.data)
    artifacts=args.runtime/'agentic_uav/artifacts'
    pair=[artifacts/'corridors_v1_actual_seed42',artifacts/'corridors_v1_zero_seed42']
    from agentic_uav.models.inference import load_pair
    models,_,records=load_pair(pair)
    baseline=models[0].requires_grad_(False).eval()
    manifest=json.loads((args.data/'manifest.json').read_text())
    data=encode(args.data,manifest['records'],baseline)
    readout=artifacts/'joint_action_ramps_seed42/original_recalibrated_readout.npz'
    with np.load(readout,allow_pickle=False) as z:
        if str(z['checkpoint_sha256'])!=records[0]['sha256']:raise ValueError('Readout/checkpoint mismatch')
        matrix=torch.from_numpy(z['matrix'].astype(np.float32))
    report=dict(experiment='jepa_action_v1',control_eligible=False,test_evaluated=False,
        audit=check,protocol=dict(seed=42,updates=200,learning_rate=1e-4,optimizer='Adam',
        loss='mean rollout L1 + mean sibling-effect L1 relative to brake; four prediction steps',
        initialization='identical frozen baseline checkpoint',selection='fixed final update',
        evaluation='existing development train/validation only; no fresh test set'),
        sources=records,readout_sha256=hashlib.sha256(readout.read_bytes()).hexdigest(),
        baseline={s:evaluate(baseline,d,matrix) for s,d in data.items()},arms={})
    args.output.mkdir(parents=True,exist_ok=False)
    for mode in ('full_predictor','action_columns'):
        candidate,losses=train(baseline,data['train'],mode,200,1e-4)
        report['arms'][mode]=dict(metrics={s:evaluate(candidate,d,matrix) for s,d in data.items()},losses=losses)
        torch.save(dict(format='jepa_journal_pilot_v1',control_eligible=False,model=candidate.state_dict(),
                        mode=mode,source_sha256=records[0]['sha256'],dataset_sha256=check['dataset_sha256']),
                   args.output/(mode+'.pt'))
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print('Pilot completed. Dedicated research artifacts only; no planner deployment.')

if __name__=='__main__':main()

