"""Publish generated journal evidence from Gowa using a repository-scoped deploy key."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

REPO='https://github.com/thekill022/JEPTERA-journal.git'
PUSH='ssh://git@ssh.github.com:443/thekill022/JEPTERA-journal.git'

def command(args, cwd, env):
    result=subprocess.run(args,cwd=cwd,env=env,text=True,capture_output=True,timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr[-1500:])
    return result.stdout

def publish(experiment, checkout, env):
    if not (checkout/'.git').exists():
        command(['git','clone',REPO,str(checkout)],experiment,env)
    command(['git','pull','--ff-only','origin','main'],checkout,env)
    command(['git','config','user.name','JEPTERA experiment'],checkout,env)
    command(['git','config','user.email','experiment@users.noreply.github.com'],checkout,env)
    source=experiment/'site'
    report=json.loads((source/'data.json').read_text())
    for path in source.rglob('*'):
        if not path.is_file() or path.suffix=='.tmp' or path.name=='index.html':
            continue
        rel=path.relative_to(source)
        target=checkout/'site'/rel
        if path.suffix in ('.mp4','.png') and target.exists() and target.stat().st_size==path.stat().st_size:
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_suffix(target.suffix+'.tmp')
        shutil.copyfile(path,temporary);temporary.replace(target)
    command(['git','add','--','site'],checkout,env)
    if command(['git','diff','--cached','--name-only'],checkout,env).strip():
        command(['git','commit','-m',f"Journal baseline: {report['completed']}/100 flights, {report['videos']} replays"],checkout,env)
        command(['git','push',PUSH,'main'],checkout,env)
    print(datetime.now(timezone.utc).isoformat(),{k:report.get(k) for k in ('phase','completed','videos','error')},flush=True)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--checkout',type=Path,required=True)
    parser.add_argument('--ssh-key',type=Path,required=True)
    parser.add_argument('--known-hosts',type=Path,required=True)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    env=os.environ.copy()
    env['GIT_TERMINAL_PROMPT']='0'
    env['GIT_SSH_COMMAND']='ssh -i '+shlex.quote(str(args.ssh_key))+' -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile='+shlex.quote(str(args.known_hosts))
    while True:
        try:
            result=publish(args.experiment,args.checkout,env)
            if args.once or result['phase'] in ('complete','incomplete','interrupted'):
                return 0
        except (OSError,RuntimeError,ValueError,subprocess.TimeoutExpired) as error:
            print(datetime.now(timezone.utc).isoformat(),type(error).__name__,str(error)[-1500:],flush=True)
            if args.once:return 1
        time.sleep(300)

if __name__=='__main__':
    raise SystemExit(main())

