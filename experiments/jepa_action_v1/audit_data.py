"""Audit paired action data without importing torch or a simulator."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

BRANCHES=('forward','brake','left','right')

def audit(root):
    root=Path(root).resolve()
    raw=(root/'manifest.json').read_bytes()
    manifest=json.loads(raw)
    if manifest.get('format')!='jepa_action_branches_v1' or not manifest.get('complete'):
        raise ValueError('Complete paired branch dataset required')
    groups=defaultdict(set);files=set();rows=[];digests=defaultdict(set)
    for record in manifest['records']:
        split=record['split']
        if split not in ('train','validation'):raise ValueError('Unexpected split')
        path=(root/record['file']).resolve()
        if not path.is_relative_to(root) or record['file'] in files:raise ValueError('Invalid or duplicate path')
        files.add(record['file'])
        payload=path.read_bytes()
        digest=hashlib.sha256(payload).hexdigest()
        if digest!=record['sha256']:raise ValueError('Sample hash mismatch')
        groups[split].add(record['group']);digests[split].add(digest)
        with np.load(path,allow_pickle=False) as z:
            expected={'context_states':(8,20),'context_voxels':(8,40,40,20),
                      'context_origins':(8,3),'past_actions':(7,4),'nominal_goal':(3,)}
            for branch in BRANCHES:
                expected.update({branch+'_states':(4,20),branch+'_voxels':(4,40,40,20),
                                 branch+'_origins':(4,3),branch+'_actions':(4,4)})
            for key,shape in expected.items():
                if z[key].shape!=shape or not np.isfinite(z[key]).all():raise ValueError('Invalid '+key)
                if 'voxels' in key and (z[key].dtype!=np.uint8 or not np.isin(z[key],[0,1,2]).all()):
                    raise ValueError('Invalid occupancy labels')
            for prefix in ('context',*BRANCHES):
                states=z[prefix+'_states']
                if not np.allclose(z[prefix+'_origins'],np.floor(states[:,:3])-[20,20,10]):
                    raise ValueError('Voxel origin/state mismatch')
                if not np.allclose(np.linalg.norm(states[:,3:7],axis=1),1,atol=1e-3):
                    raise ValueError('Invalid orientation')
            actions=np.stack([z[b+'_actions'] for b in BRANCHES])
            # The collector stores mean interval commands normalized by [5,5,5,pi].
            if np.max(np.abs(actions[:,:,:3]))>1.001:raise ValueError('Command normalization mismatch')
            physical=np.stack([z[b+'_states'][:,:3] for b in BRANCHES])
            effect=physical[[0,2,3]]-physical[1]
            rows.append(dict(split=split,group=record['group'],file=record['file'],
                family=record.get('family','unknown'),
                final_effect_mean_m=float(np.linalg.norm(effect[:,-1],axis=-1).mean()),
                interval_speed_max_mps=float(np.linalg.norm(actions[:,:,:3]*5,axis=-1).max()),
                action_branches_distinct=len({a.tobytes() for a in actions})))
    if not groups['train'] or not groups['validation'] or groups['train']&groups['validation']:
        raise ValueError('Missing split or group leakage')
    if digests['train']&digests['validation']:raise ValueError('Sample leakage')
    return dict(dataset_sha256=hashlib.sha256(raw).hexdigest(),contexts=len(rows),
        branches_per_context=4,trajectories=len(rows)*4,
        split_counts=dict(Counter(r['split'] for r in rows)),
        independent_groups={k:len(v) for k,v in groups.items()},
        family_counts=dict(Counter(r['family'] for r in rows)),
        interval_seconds=.2,horizon_seconds=.8,
        group_disjoint=True,sample_hashes_verified=True,
        note='36 contexts do not mean 36 independent routes. Timing provenance is from collector metadata; raw control-tick alignment is not proven by these interval samples.',
        rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=audit(args.data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))

if __name__=='__main__':main()

