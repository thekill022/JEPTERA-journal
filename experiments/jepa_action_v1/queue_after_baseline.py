"""Queue the offline JEPA pilot behind completion of the untouched baseline batch."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BASELINE=Path('/Users/gibran/journal_experiments/extended_50_20261203')
ROOT=Path(__file__).resolve().parent
DATA=Path('/Users/gibran/gib_uav_research/debug_views/jepa_branch_dataset_ramps')
EXPECTED_DATA='726c501b3539f0051a84b0eef57007d490cc0bccf515bb115ee8f7b49fe6c543'

def status(state,**fields):
    value=dict(state=state,updated_at=datetime.now(timezone.utc).isoformat(),**fields)
    temporary=ROOT/'status.json.tmp'
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(ROOT/'status.json')

def ready(report):
    return (report.get('phase')=='complete' and report.get('completed')==100
            and report.get('videos')==100 and report.get('error')==0
            and report.get('interrupted')==0
            and len(report.get('groups',[]))==2
            and all(g['completed']==50 for g in report['groups']))

def self_check():
    sample=dict(phase='complete',completed=100,videos=100,error=0,interrupted=0,groups=[dict(completed=50),dict(completed=50)])
    assert ready(sample)
    for key,value in [('phase','simulation'),('completed',99),('videos',99),('error',1),('interrupted',1)]:
        candidate=dict(sample);candidate[key]=value;assert not ready(candidate)
    candidate=dict(sample,groups=[dict(completed=49),dict(completed=51)])
    assert not ready(candidate)
    print('Training gate rejects unfinished flights, missing videos, errors and unequal arm counts')

def main():
    if '--self-check' in sys.argv:self_check();return 0
    try:
        while True:
            report=json.loads((BASELINE/'site/data.json').read_text())
            if ready(report):break
            if report.get('phase') in ('incomplete','interrupted'):
                status('blocked',reason='Baseline did not complete cleanly; no training started')
                return 1
            pid=int((BASELINE/'experiment.pid').read_text())
            try:os.kill(pid,0)
            except ProcessLookupError:
                status('blocked',reason='Baseline process is no longer active; no training started')
                return 1
            status('waiting_for_baseline',completed=report.get('completed'),videos=report.get('videos'),
                   reason='No model loading, data encoding, collection or training while baseline runs')
            time.sleep(60)
        if hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest()!=EXPECTED_DATA:
            raise ValueError('Dataset identity changed after audit')
        protocol=json.loads((BASELINE/'outputs/extended-50/protocol.json').read_text())
        source=BASELINE/'runtime'
        actual=source/'agentic_uav/artifacts/corridors_v1_actual_seed42/last.pt'
        if hashlib.sha256(actual.read_bytes()).hexdigest()!=protocol['identity']['artifacts']['actual_model']:
            raise ValueError('Baseline checkpoint identity changed')
        runtime=ROOT/'runtime'
        shutil.copytree(source,runtime)
        data=ROOT/'data'
        shutil.copytree(DATA,data)
        status('self_check',baseline_complete=True)
        subprocess.run([sys.executable,str(ROOT/'train_pilot.py'),'--runtime',str(runtime),'--self-check'],check=True)
        status('training',baseline_complete=True,control_eligible=False)
        subprocess.run([sys.executable,'-u',str(ROOT/'train_pilot.py'),'--runtime',str(runtime),
                        '--data',str(data),'--output',str(ROOT/'output')],check=True)
        status('complete',control_eligible=False,report='output/report.json',baseline_complete=True)
        return 0
    except BaseException as error:
        status('failed',error=type(error).__name__+': '+str(error),control_eligible=False)
        raise

if __name__=='__main__':raise SystemExit(main())

