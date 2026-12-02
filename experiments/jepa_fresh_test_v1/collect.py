"""Headless fresh-test collector; model-free scripted action siblings."""
import argparse,copy,hashlib,json,random,sys
from collections import deque
from pathlib import Path
import numpy as np
from protocol import protocol

BRANCHES=('forward','brake','left','right')
def slew(current,target):
    change=np.asarray(target)-current
    return current+change*min(1.,(2/30)/max(np.linalg.norm(change),1e-12))

def targets(bearing,speed,family):
    result={}
    for name,angle,sign in [('forward',0,0),('brake',0,0),('left',.5,1),('right',-.5,-1)]:
        if family=='combined_vertical':angle*=.36
        value=np.array([speed*np.cos(bearing+angle),speed*np.sin(bearing+angle),
                        .8*sign if family=='combined_vertical' else 0.])
        if name=='brake':value[:]=0
        result[name]=value*min(1.,5/max(np.linalg.norm(value),1e-12))
    return result

def self_check():
    assert np.isclose(np.linalg.norm(slew(np.zeros(3),[5,0,0])),2/30)
    assert np.array_equal(slew(np.zeros(3),[0,0,0]),np.zeros(3))
    for family in ('planar','combined_vertical'):
        commands=targets(.7,4.5,family)
        assert set(commands)==set(BRANCHES)
        assert all(np.linalg.norm(c)<=5 for c in commands.values())
        assert np.array_equal(commands['brake'],np.zeros(3))
    print('Slew and scripted test-command checks passed')

def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)

def collect(runtime,output):
    sys.path.insert(0,str(runtime))
    import pybullet as p
    from agentic_uav.gym.environment import AgenticNavAviary
    from agentic_uav.models.voxel_context import VoxelContext
    from agentic_uav.planners.obstacle_map import RollingObstacleMap
    output.mkdir(parents=True,exist_ok=False)
    plan=protocol();write(output/'protocol.json',plan)
    manifest=dict(format='jepa_action_branches_v1',complete=False,split_unit='whole fresh route',
                  protocol=plan,records=[],failures=[],collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for route in plan['routes']:
        env=None;snapshot=None
        try:
            heading=np.array([np.cos(route['bearing_rad']),np.sin(route['bearing_rad'])])
            start=np.array(route['start_xy'],float)
            goal=np.r_[start+heading*110,16.]
            env=AgenticNavAviary(n_static=0,n_dynamic=0,sensor_mode='lidar',
                lidar_h=144,lidar_v=9,lidar_range=40,lidar_scan_pattern='staggered',
                arena_half=220,speed_limit=5,episode_len_sec=200,
                cruise_altitude_agl=16,allow_vertical=True,ground_mission=True,
                start_xy=start,goal_pos=goal,gui=False,map_obj_path=None)
            env.reset(seed=route['seed'])
            goal=env.mission.nominal_landing_target.copy()
            perpendicular=np.array([-heading[1],heading[0]])
            # Fresh static landmarks remain outside the scripted flight corridor.
            for j in range(4):
                xy=start+heading*(8+18*j)+perpendicular*(route['landmark_offset_m']*(-1 if j%2 else 1))
                shape=p.createCollisionShape(p.GEOM_BOX,halfExtents=[2+j*.2,2,12],physicsClientId=env.CLIENT)
                body=p.createMultiBody(baseMass=0,baseCollisionShapeIndex=shape,basePosition=[*xy,12],physicsClientId=env.CLIENT)
                env.obstacle_ids.append(body)
            env._lidar_cache=None
            mapper=VoxelContext()
            mapper.voxel_shape=np.array([40,40,20]);mapper.voxel_cache=None
            mapper.voxel_map=RollingObstacleMap(map_radius=31,resolution=1,sensor_range=40,ttl_steps=180)
            current=np.zeros(3)
            def observe():
                step=env.step_counter//env.PYB_STEPS_PER_CTRL
                voxel=mapper._voxel_observation(env.get_lidar_scan(),step,'')
                return dict(state=env._getDroneStateVector(0).copy(),grid=voxel['voxels'],
                            origin=voxel['voxel_origin'],step=step)
            def tick(command):
                norm=np.linalg.norm(command)
                action=np.zeros((1,4),dtype=np.float32)
                if norm:action[0,:3]=command/norm;action[0,3]=norm/5
                before=env._getDroneStateVector(0).copy()
                _,_,terminated,truncated,info=env.step(action)
                if info.get('collision') or terminated or truncated:
                    raise ValueError('Test sample collided, terminated or truncated')
                actual=action[0,:3]*5*abs(float(action[0,3]))
                row=observe()
                return row,np.r_[actual/5,0.].astype(np.float32),before
            rows=deque([observe()],maxlen=43);commands=deque(maxlen=42)
            for _ in range(1800):
                if env.mission_phase=='navigation':break
                _,_,command=env.mission.compute_action(env._getDroneStateVector(0),5)
                row,action,_=tick(np.asarray(command))
                rows.append(row);commands.append(action)
            else:raise ValueError('Takeoff did not reach navigation')
            for context in route['contexts']:
                bearing=route['bearing_rad']+context['warmup_yaw_offset_rad']
                target=np.array([context['speed_mps']*np.cos(bearing),
                                 context['speed_mps']*np.sin(bearing),context['warmup_vz_mps']])
                target*=min(1.,5/max(np.linalg.norm(target),1e-12))
                for _ in range(90):
                    current=slew(current,target)
                    row,action,_=tick(current);rows.append(row);commands.append(action)
                assert len(rows)==43 and len(commands)==42
                history=list(rows)[::6];past=np.stack(commands).reshape(7,6,4).mean(1)
                assert np.array_equal(np.diff([r['step'] for r in history]),np.full(7,6))
                snapshot=p.saveState(physicsClientId=env.CLIENT)
                saved=copy.deepcopy(env.__dict__);mapping=copy.deepcopy(mapper)
                applied=current.copy();rng=random.getstate();nrng=np.random.get_state()
                branches={};branch_targets=targets(bearing,context['speed_mps'],context['family'])
                for name in (*BRANCHES,'forward_replay'):
                    p.restoreState(stateId=snapshot,physicsClientId=env.CLIENT)
                    env.__dict__.clear();env.__dict__.update(copy.deepcopy(saved))
                    mapper=copy.deepcopy(mapping);current=applied.copy()
                    random.setstate(rng);np.random.set_state(nrng)
                    observations=[];acts=[];states=[];before_states=[]
                    command_target=branch_targets['forward' if name=='forward_replay' else name]
                    for offset in range(24):
                        current=slew(current,command_target)
                        row,action,before=tick(current)
                        acts.append(action);states.append(row['state']);before_states.append(before)
                        if (offset+1)%6==0:observations.append(row)
                    assert np.array_equal(np.array(states[:-1]),np.array(before_states[1:]))
                    branches[name]=dict(rows=observations,actions=np.stack(acts).reshape(4,6,4).mean(1),
                                        tick_states=np.stack(states),tick_before=np.stack(before_states),tick_actions=np.stack(acts))
                replay=float(np.abs(branches['forward']['tick_states']-branches['forward_replay']['tick_states']).max())
                assert replay<=1e-6
                for x,y in zip(branches['forward']['rows'],branches['forward_replay']['rows']):
                    assert np.array_equal(x['grid'],y['grid'])
                p.restoreState(stateId=snapshot,physicsClientId=env.CLIENT)
                env.__dict__.clear();env.__dict__.update(saved);mapper=mapping;current=applied
                random.setstate(rng);np.random.set_state(nrng)
                p.removeState(stateUniqueId=snapshot,physicsClientId=env.CLIENT);snapshot=None
                arrays=dict(context_states=np.stack([r['state'] for r in history]),
                    context_voxels=np.stack([r['grid'] for r in history]),
                    context_origins=np.stack([r['origin'] for r in history]),past_actions=past,
                    context_steps=np.array([r['step'] for r in history]),nominal_goal=goal)
                for name in BRANCHES:
                    b=branches[name]
                    arrays.update({name+'_states':np.stack([r['state'] for r in b['rows']]),
                        name+'_voxels':np.stack([r['grid'] for r in b['rows']]),
                        name+'_origins':np.stack([r['origin'] for r in b['rows']]),
                        name+'_actions':b['actions'],name+'_tick_states':b['tick_states'],
                        name+'_tick_before':b['tick_before'],name+'_tick_actions':b['tick_actions']})
                assert all(np.isfinite(v).all() for v in arrays.values())
                file=Path('test')/route['id']/f"context_{context['index']:03d}.npz"
                path=output/file;path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as stream:np.savez_compressed(stream,**arrays)
                group=hashlib.sha256(json.dumps(route,sort_keys=True).encode()).hexdigest()
                manifest['records'].append(dict(split='test',group=group,file=file.as_posix(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),route=route['id'],
                    family=context['family'],target_speed_mps=context['speed_mps'],
                    replay_max_abs_state_error=replay))
                write(output/'manifest.json',manifest)
                print('SAVED',route['id'],context['index'],flush=True)
        except BaseException as error:
            manifest['failures'].append(dict(route=route['id'],error=type(error).__name__+': '+str(error)))
            write(output/'manifest.json',manifest)
            raise
        finally:
            if env is not None:
                if snapshot is not None:p.removeState(stateUniqueId=snapshot,physicsClientId=env.CLIENT)
                env.close()
    manifest['complete']=len(manifest['records'])==36 and not manifest['failures']
    write(output/'manifest.json',manifest)
    assert manifest['complete']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    else:
        if args.runtime is None or args.output is None:parser.error('--runtime and --output required')
        collect(args.runtime.resolve(),args.output.resolve())

