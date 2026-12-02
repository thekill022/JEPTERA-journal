"""Frozen fresh-test protocol. No model selection or fitting uses this dataset."""
import hashlib,json
from pathlib import Path

def protocol():
    routes=[]
    for i,bearing in enumerate((.20,.85,1.60,2.30,3.75,5.10)):
        routes.append(dict(id=f'fresh_route_{i:02d}',seed=3100+i,
            start_xy=[-17+7*i,13-5*i],bearing_rad=bearing,
            landmark_offset_m=22+2*i,
            contexts=[dict(index=k,speed_mps=(2.,3.5,4.5)[k%3],
                 family='planar' if k%2==0 else 'combined_vertical',
                 warmup_yaw_offset_rad=(0.,.65,-.65,.35,-.35,.8)[k],
                 warmup_vz_mps=(0.,.5,-.5,0.,.6,-.6)[k]) for k in range(6)]))
    return dict(id='jepa_fresh_test_v1',split='test',routes=routes,
        contexts=36,branches=144,context_observations=8,control_hz=30,
        interval_ticks=6,horizon_ticks=24,horizon_seconds=.8,
        checkpoint='frozen_original_predictor',candidate='baseline_stable_readout.npz',
        reference='original_recalibrated_readout.npz',
        fit_allowed=False,selection_allowed=False,
        decision='Descriptive mean and P95 at each horizon; no automatic deployment',
        limits=['Six new scripted static route groups, not dynamic-navigation evaluation.',
                'Any collided or incomplete context is recorded as an invalid prediction sample and makes the intended test incomplete; no replacement.',
                'No efficacy claims until all planned contexts and protocol checks finish.'])

def self_check():
    p=protocol()
    assert len({r['id'] for r in p['routes']})==6
    assert len({r['seed'] for r in p['routes']})==6
    assert sum(len(r['contexts']) for r in p['routes'])==36
    assert all(0<c['speed_mps']<=5 for r in p['routes'] for c in r['contexts'])
    assert not p['fit_allowed'] and not p['selection_allowed']
    known=json.loads((Path(__file__).parents[1]/'jepa_action_v1/data_audit.json').read_text())
    ids={r['group'] for r in known['rows']}
    for route in p['routes']:
        group=hashlib.sha256(json.dumps(route,sort_keys=True).encode()).hexdigest()
        assert group not in ids
    print('Fresh-test protocol: 6 routes, 36 contexts, 144 branches; fitting forbidden')

if __name__=='__main__':
    self_check()

