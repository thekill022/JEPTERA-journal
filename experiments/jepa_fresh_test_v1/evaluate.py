"""Evaluate a sealed fresh test once; never fit or select model parameters."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--sealed',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Test output exists; do not overwrite or repeatedly tune to this test')
    lock=json.loads((a.sealed/'lock.json').read_text())
    manifest=json.loads((a.data/'manifest.json').read_text())
    if not manifest.get('complete') or manifest.get('failures') or len(manifest['records'])!=36:
        raise ValueError('The planned fresh test is incomplete')
    if manifest['protocol']!=lock['protocol']:raise ValueError('Collection protocol changed')
    records=manifest['records'];groups={r['group'] for r in records}
    if len(groups)!=6 or groups & set(lock['development_groups']):raise ValueError('Group mismatch')
    planned={(r['id'],k) for r in lock['protocol']['routes'] for k in range(6)}
    observed={(r['route'],int(Path(r['file']).stem.split('_')[-1])) for r in records}
    if observed!=planned or len(records)!=len(observed):raise ValueError('Missing or duplicated planned contexts')
    for record in records:
        path=(a.data/record['file']).resolve()
        if not path.is_relative_to(a.data.resolve()) or digest(path)!=record['sha256']:
            raise ValueError('Sample identity mismatch')
        if record['split']!='test' or record['replay_max_abs_state_error']>1e-6:
            raise ValueError('Unexpected split/replay')
        with np.load(path,allow_pickle=False) as z:
            if z['context_states'].shape!=(8,20) or not np.array_equal(np.diff(z['context_steps']),np.full(7,6)):
                raise ValueError('Context timing mismatch')
            for branch in ('forward','brake','left','right'):
                states=z[branch+'_tick_states'];before=z[branch+'_tick_before'];actions=z[branch+'_tick_actions']
                if states.shape!=(24,20) or actions.shape!=(24,4):raise ValueError('Tick shape mismatch')
                if not np.isfinite(np.r_[states.ravel(),actions.ravel()]).all():raise ValueError('Nonfinite trace')
                if not np.array_equal(before[0],z['context_states'][-1]):raise ValueError('Initial branch state differs')
                if not np.array_equal(before[1:],states[:-1]):raise ValueError('Transition discontinuity')
                if not np.array_equal(states[5::6],z[branch+'_states']):raise ValueError('Target alignment mismatch')
                if not np.allclose(actions.reshape(4,6,4).mean(1),z[branch+'_actions'],atol=1e-7):
                    raise ValueError('Action interval alignment mismatch')
    sys.path.insert(0,str(a.runtime.resolve()))
    sys.path.insert(0,str(Path(__file__).parents[1]/'jepa_action_v1'))
    import torch
    from agentic_uav.models.inference import load_pair,rollout
    from train_pilot import encode,effect
    from calibrate_readouts import metrics
    torch.set_num_threads(2)
    artifacts=a.runtime/'agentic_uav/artifacts'
    checkpoint=artifacts/'corridors_v1_actual_seed42/last.pt'
    if digest(checkpoint)!=lock['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    models,_,_=load_pair([checkpoint.parent,artifacts/'corridors_v1_zero_seed42'])
    model=models[0].requires_grad_(False).eval()
    data=encode(a.data,records,model)['test']
    with torch.no_grad():
        predicted=rollout(model,data[0],data[1],4)
        x=effect(predicted).numpy().astype(np.float64)
        y=effect(data[3]).numpy().astype(np.float64)
    report=dict(protocol_id=lock['protocol']['id'],dataset_sha256=digest(a.data/'manifest.json'),
        contexts=36,route_groups=6,fit_performed=False,control_eligible=False,
        models={},metrics_scope='Displacement effects relative to brake sibling; not navigation success')
    all_errors={}
    for name in ('baseline','stable'):
        path=a.sealed/(name+'_readout.npz')
        if digest(path)!=lock['readouts'][name]:raise ValueError('Readout changed after sealing')
        with np.load(path,allow_pickle=False) as z:
            matrix=z['matrix']
            if str(z['checkpoint_sha256'])!=lock['checkpoint_sha256']:raise ValueError('Wrong predictor/readout pair')
        result=metrics(matrix,x,y)
        result['per_route']={}
        for route in sorted({r['route'] for r in records}):
            indices=[i for i,r in enumerate(records) if r['route']==route]
            result['per_route'][route]=metrics(matrix,x[indices],y[indices])
        error=np.linalg.norm(x@matrix-y,axis=-1)
        all_errors[name]=error
        report['models'][name]=result
    report['paired_route_final_mean_delta_m']={route:
        report['models']['stable']['per_route'][route]['final_effect_error_m']-
        report['models']['baseline']['per_route'][route]['final_effect_error_m']
        for route in report['models']['baseline']['per_route']}
    report['limitations']=['Six scripted static routes; no dynamic obstacle navigation or hardware test.',
        'P95 pools correlated branches; report route-level results alongside pooled means.',
        'If used for another design iteration, this dataset becomes development data and a new test is needed.']
    a.output.mkdir()
    (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    np.savez_compressed(a.output/'prediction_errors.npz',**all_errors)
    print('SEALED_TEST_RESULT',json.dumps({k:dict(mean=v['final_effect_error_m'],p95=v['final_effect_p95_m']) for k,v in report['models'].items()}))

if __name__=='__main__':main()

