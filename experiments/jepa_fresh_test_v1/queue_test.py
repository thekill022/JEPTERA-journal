"""Run the sealed prediction test only after all baseline flights and videos finish."""
from datetime import datetime,timezone
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
BASE=Path('/Users/gibran/journal_experiments/extended_50_20261203')
ROOT=Path(__file__).resolve().parent
def write_status(state,**fields):
    value=dict(state=state,updated_at=datetime.now(timezone.utc).isoformat(),**fields)
    tmp=ROOT/'status.json.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(ROOT/'status.json')
def ready(d):
    return (d.get('phase')=='complete' and d.get('completed')==100 and d.get('videos')==100
        and d.get('error')==0 and d.get('interrupted')==0
        and len(d.get('groups',[]))==2 and all(g['completed']==50 for g in d['groups']))
def main():
    while True:
        d=json.loads((BASE/'site/data.json').read_text())
        if ready(d):break
        if d.get('phase') in ('incomplete','interrupted'):
            write_status('blocked',reason='Baseline did not complete cleanly; no collection started');return 1
        try:os.kill(int((BASE/'experiment.pid').read_text()),0)
        except ProcessLookupError:
            write_status('blocked',reason='Baseline process inactive; no collection started');return 1
        write_status('waiting_for_baseline',completed=d.get('completed'),videos=d.get('videos'))
        time.sleep(60)
    runtime=ROOT/'runtime'
    shutil.copytree(BASE/'runtime',runtime)
    lock=json.loads((ROOT/'sealed/lock.json').read_text())
    for name,expected in lock['source_sha256'].items():
        if hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Sealed source changed: '+name)
    source=runtime/'agentic_uav/artifacts/corridors_v1_actual_seed42/last.pt'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=lock['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint mismatch')
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join(map(str,[runtime,BASE/'upstream',BASE/'dependencies']))
    write_status('collecting',baseline_complete=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'collect.py'),'--runtime',str(runtime),
                    '--output',str(ROOT/'data')],env=env,cwd=ROOT,check=True)
    write_status('evaluating',baseline_complete=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'evaluate.py'),'--runtime',str(runtime),
        '--data',str(ROOT/'data'),'--sealed',str(ROOT/'sealed'),'--output',str(ROOT/'result')],
        env=env,cwd=ROOT,check=True)
    public=BASE/'site/fresh-test-v1';public.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'result/report.json',public/'report.json')
    shutil.copyfile(ROOT/'sealed/lock.json',public/'protocol-lock.json')
    write_status('complete',report='result/report.json',deployment_performed=False)
    shutil.copyfile(ROOT/'status.json',public/'status.json')
    # Separate publication checkout avoids changing the baseline publisher's worktree.
    args=[sys.executable,str(BASE/'publish_from_server.py'),'--experiment',str(BASE),
        '--checkout',str(ROOT/'publication'),'--ssh-key',str(BASE/'.journal_publish_key'),
        '--known-hosts',str(BASE/'.github_known_hosts'),'--once']
    for attempt in range(3):
        if subprocess.run(args,cwd=ROOT).returncode==0:break
        if attempt<2:time.sleep(15)
    else:raise RuntimeError('Test completed but automatic publication failed')
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        write_status('failed',error=type(error).__name__+': '+str(error))
        raise

