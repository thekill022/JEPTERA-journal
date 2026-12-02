"""Extended gym journal baseline: 50 paired seeds, two frozen controller arms."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

ARMS = ('mpc_pid_safety', 'jepa_mpc_pid_safety')
SEEDS = tuple(range(2000, 2050))
COMPLETE = {'landed', 'collision', 'truncated', 'step_limit'}
LABELS = dict(zip(ARMS, ('MPC–PID + safety', 'JEPA–MPC–PID + safety')))

def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temporary.replace(path)

def wilson(success, total):
    if not total:
        return None
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total)) / denominator
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return [0. if success == 0 else max(0, center-half),
            1. if success == total else min(1, center+half)]

def paired_stats(rows):
    lookup = {(r['seed'], r['arm']): r['status'] for r in rows}
    counts = dict(both_success=0, nominal_only=0, jepa_only=0, neither_success=0)
    for seed in SEEDS:
        a, b = (lookup.get((seed, arm)) for arm in ARMS)
        if a not in COMPLETE or b not in COMPLETE:
            continue
        key = ('both_success' if a == b == 'landed' else
               'nominal_only' if a == 'landed' else 'jepa_only' if b == 'landed'
               else 'neither_success')
        counts[key] += 1
    discordant = counts['nominal_only'] + counts['jepa_only']
    tail = min(counts['nominal_only'], counts['jepa_only'])
    counts['mcnemar_exact_two_sided_p'] = (
        min(1., 2 * sum(math.comb(discordant, k) for k in range(tail+1)) / 2**discordant)
        if discordant else 1.)
    counts['completed_pairs'] = sum(counts[k] for k in ('both_success','nominal_only','jepa_only','neither_success'))
    return counts

def snapshot(runtime, output, site, phase, batch_returncode=None, video_errors=None):
    from agentic_uav.gym.ablation import rows_for, summaries, read_json
    if not (output/'protocol.json').exists():
        return
    protocol = read_json(output/'protocol.json')
    assert protocol['seeds'] == list(SEEDS) and protocol['arms'] == list(ARMS)
    assert protocol['scenes'] == ['extended'] and protocol['max_steps'] == 12000
    attempts = read_json(output/'attempts.json') if (output/'attempts.json').exists() else {}
    rows = rows_for(output, protocol, attempts)
    groups = summaries(protocol, rows)
    site.mkdir(parents=True, exist_ok=True)
    public_rows = []
    for row in rows:
        row = dict(row)
        key = f"jobs/extended/seed_{row['seed']}/{row['arm']}"
        directory = output/key
        row['status'] = ('running' if phase == 'simulation' and attempts.get(key,{}).get('status') == 'running' and not (directory/'report.json').exists() else row['status'])
        stem = f"{row['seed']}-{row['arm']}"
        row['video'] = f"media/{stem}.mp4" if (site/'media'/f'{stem}.mp4').exists() else None
        row['poster'] = f"media/{stem}.png" if (site/'media'/f'{stem}.png').exists() else None
        row['report'] = None
        if (directory/'report.json').exists():
            target = site/'reports'/f'{stem}.json'
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(directory/'report.json', target)
            row['report'] = 'reports/'+target.name
        public_rows.append(row)
    groups = [dict(g, label=LABELS[g['arm']], success_ci95=wilson(g['landed'],g['completed']),
                   running=sum(r['arm']==g['arm'] and r['status']=='running' for r in public_rows),
                   interrupted=sum(r['arm']==g['arm'] and r['status']=='interrupted' for r in public_rows))
              for g in groups]
    result = dict(
        experiment='extended-paired-50-v1',
        stage='journal-baseline-before-jepa-improvements',
        phase=phase,
        updated_at=datetime.now(timezone.utc).isoformat(),
        scheduled=100, completed=sum(r['status'] in COMPLETE for r in rows),
        error=sum(r['status']=='error' for r in rows),
        interrupted=sum(r['status']=='interrupted' for r in public_rows),
        pending=sum(r['status']=='pending' for r in public_rows),
        running=sum(r['status']=='running' for r in public_rows),
        videos=sum(bool(r['video']) for r in public_rows),
        batch_returncode=batch_returncode, video_errors=video_errors or [],
        groups=groups, paired=paired_stats(rows), runs=public_rows)
    atomic_json(site/'data.json', result)
    # Publish reproducibility identity without native user-directory paths.
    public_protocol = {k:v for k,v in protocol.items() if k != 'config_path'}
    host_identity = Path(__file__).parent/'runtime_identity.json'
    if host_identity.exists():
        public_protocol['journal_runtime'] = read_json(host_identity)
    public_protocol['journal_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    atomic_json(site/'protocol.json', public_protocol)
    shutil.copyfile(output/'config.json', site/'config.json')
    with (site/'runs.csv').open('w',newline='',encoding='utf8') as stream:
        fields=list(public_rows[0])
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(public_rows)
    return result

def check_video(path):
    if not path.is_file() or path.stat().st_size < 1000:
        raise ValueError('Video missing or empty: '+str(path))
    subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','null','-'],check=True,
                   stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)

def self_check():
    assert wilson(0,0) is None
    lo, hi = wilson(25,50)
    assert lo < .5 < hi and abs((lo+hi)-1) < 1e-12
    assert wilson(0,50)[0] == 0 and wilson(50,50)[1] == 1
    sample=[]
    for seed,statuses in [(2000,('landed','landed')),(2001,('collision','landed')),(2002,('landed','step_limit')),(2003,('collision','collision')),(2004,('error','landed'))]:
        sample += [dict(seed=seed,arm=arm,status=status) for arm,status in zip(ARMS,statuses)]
    paired=paired_stats(sample)
    assert paired['completed_pairs']==4
    assert all(paired[k]==1 for k in ('both_success','nominal_only','jepa_only','neither_success'))
    assert paired['mcnemar_exact_two_sided_p']==1.
    assert len(SEEDS)==50 and len(set(SEEDS))==50 and len(ARMS)*len(SEEDS)==100
    print('Journal protocol, confidence interval, and paired-accounting checks passed')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--site',type=Path,default=Path(__file__).resolve().parent/'site')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--publish-only',action='store_true')
    parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:
        self_check();return 0
    if not args.runtime or not args.output:
        parser.error('--runtime and --output required')
    runtime=args.runtime.resolve();output=args.output.resolve();site=args.site.resolve()
    if not (runtime/'agentic_uav/gym/ablation.py').is_file():
        parser.error('--runtime must contain the frozen agentic_uav package')
    sys.path.insert(0,str(runtime))
    if args.publish_only:
        snapshot(runtime,output,site,'snapshot');return 0
    if output.exists() and not args.resume:
        parser.error('Output exists; use --resume with the identical frozen runtime')
    from agentic_uav.gym.conditions import make_condition
    conditions=[make_condition('training_gym',seed) for seed in SEEDS]
    assert len({s['comparison_condition']['sha256'] for s in conditions})==50
    command=[sys.executable,'-u','-m','agentic_uav.gym.ablation',
             '--scenes','extended','--arms',*ARMS,'--seeds',*map(str,SEEDS),
             '--max-steps','12000','--config',str(runtime/'agentic_uav/config/navigation.yaml'),
             '--output',str(output)]
    if args.resume:command.append('--resume')
    result=None
    with (Path(__file__).parent/'batch-console.log').open('a',encoding='utf8') as log:
        child=subprocess.Popen(command,cwd=runtime,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                result=snapshot(runtime,output,site,'simulation')
                if result:print(f"completed={result['completed']}/100 running={result['running']}",flush=True)
                time.sleep(15)
        except BaseException:
            child.send_signal(__import__('signal').SIGINT)
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.terminate();child.wait(timeout=10)
            snapshot(runtime,output,site,'interrupted')
            raise
    result=snapshot(runtime,output,site,'rendering',child.returncode)
    if result is None:raise RuntimeError('Batch failed before protocol creation; inspect batch-console.log')
    errors=[]
    (site/'media').mkdir(exist_ok=True)
    for row in result['runs']:
        if row['status'] not in COMPLETE:
            continue
        directory=output/f"jobs/extended/seed_{row['seed']}/{row['arm']}"
        stem=f"{row['seed']}-{row['arm']}"
        target=site/'media'/f'{stem}.mp4'
        try:
            if not target.exists():
                render_dir=output/'replays'/stem
                render_dir.mkdir(parents=True,exist_ok=True)
                for name in ('scene.json','report.json','trace.jsonl'):
                    if not (render_dir/name).exists():
                        (render_dir/name).symlink_to(directory/name)
                video=render_dir/'flight.mp4'
                if not video.exists():
                    subprocess.run([sys.executable,'-u','-m','agentic_uav.gym.render',str(render_dir),'--speed','8','--fps','20'],cwd=runtime,check=True,stdout=log if not log.closed else None)
                check_video(video)
                if not (render_dir/'poster.png').exists():raise ValueError('Poster missing')
                temporary=target.with_suffix('.tmp')
                shutil.copyfile(video,temporary);temporary.replace(target)
                shutil.copyfile(render_dir/'poster.png',site/'media'/f'{stem}.png')
        except (subprocess.SubprocessError,ValueError,OSError) as error:
            errors.append(dict(seed=row['seed'],arm=row['arm'],error=str(error)))
        snapshot(runtime,output,site,'rendering',child.returncode,errors)
    final=snapshot(runtime,output,site,'complete' if result['completed']==100 and not errors else 'incomplete',child.returncode,errors)
    return int(final['completed']!=100 or bool(errors))

if __name__=='__main__':
    raise SystemExit(main())

