"""Runnable protocol/encoding/gate checks; does not import or start a simulator."""
from pathlib import Path
import importlib.util,json,sys,tempfile
import numpy as np
from protocol import self_check as protocol_check
from collect import self_check as collector_check
from queue_test import ready

protocol_check();collector_check()
sample=dict(phase='complete',completed=100,videos=100,error=0,interrupted=0,groups=[dict(completed=50),dict(completed=50)])
assert ready(sample)
for key,value in [('phase','simulation'),('completed',99),('videos',99),('error',1),('interrupted',1)]:
    d=dict(sample);d[key]=value;assert not ready(d)
assert not ready(dict(sample,groups=[dict(completed=49),dict(completed=51)]))
sys.path.insert(0,str(Path(__file__).parents[1]/'jepa_action_v1'))
runtime=Path('C:/Users/HP/Documents/UAV-MuJoCo/reproducibility')
if len(sys.argv)>1:runtime=Path(sys.argv[1])
sys.path.insert(0,str(runtime))
import torch
from train_pilot import encode
class Encoder:
    def encoder(self,voxels,features):
        assert voxels.shape==(12,2,40,40,20)
        assert features.shape==(12,17)
        return torch.zeros((12,64))
with tempfile.TemporaryDirectory() as directory:
    root=Path(directory)
    states=np.zeros((12,20),dtype=np.float32);states[:,2]=16;states[:,6]=1
    grids=np.ones((12,40,40,20),dtype=np.uint8)
    origins=np.floor(states[:,:3])-[20,20,10]
    arrays=dict(context_states=states[:8],context_voxels=grids[:8],
        context_origins=origins[:8],past_actions=np.zeros((7,4),np.float32),
        nominal_goal=np.array([100,0,0]))
    for branch in ('forward','brake','left','right'):
        arrays.update({branch+'_states':states[8:],branch+'_voxels':grids[8:],
            branch+'_origins':origins[8:],branch+'_actions':np.zeros((4,4),np.float32)})
    np.savez_compressed(root/'one.npz',**arrays)
    test=encode(root,[dict(split='test',file='one.npz')],Encoder())
    assert set(test)=={'test'} and test['test'][0].shape==(4,8,64)
    old=encode(root,[dict(split=s,file='one.npz') for s in ('train','validation')],Encoder())
    assert set(old)=={'train','validation'}
print('Passed: test-only encoding, existing splits, scripted commands and baseline isolation gate')

