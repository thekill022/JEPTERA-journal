"""Pull journal report assets from Gowa and publish to this repository."""
import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
REMOTE = '/Users/gibran/journal_experiments/extended_50_20261203'
PYTHON = '/Users/gibran/miniforge3/envs/drones/bin/python'
REMOTE_FETCH = """
import io,json,pathlib,sys,zipfile
root=pathlib.Path('/Users/gibran/journal_experiments/extended_50_20261203/site')
known=json.loads(sys.stdin.buffer.read())
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
 for path in root.rglob('*'):
  if not path.is_file() or path.suffix=='.tmp':continue
  rel=path.relative_to(root).as_posix()
  if rel=='index.html':continue
  if path.suffix in ('.mp4','.png') and known.get(rel)==path.stat().st_size:continue
  archive.write(path,rel)
sys.stdout.buffer.write(buffer.getvalue())
"""

def git(*args):
    return subprocess.run(['git','-c','safe.directory='+ROOT.as_posix(),'-C',str(ROOT),*args],
                          text=True,capture_output=True,check=True)

def sync(push=True):
    secret = os.environ.get('GOWA_SSH_PASSWORD')
    if not secret:
        raise RuntimeError('Set GOWA_SSH_PASSWORD in the process environment; never store it in source.')
    known={p.relative_to(ROOT/'site').as_posix():p.stat().st_size for p in (ROOT/'site').rglob('*') if p.is_file()}
    command=PYTHON+' -u -c '+shlex.quote(REMOTE_FETCH)
    args=['C:/Program Files/PuTTY/plink.exe','-batch','-T','-noagent',
          '-hostkey','SHA256:yt0+ZRG7L5lgxljlzogq6MPlihgnJdYDinGWNViGlso',
          '-proxycmd','C:/nvm4w/nodejs/node.exe C:/Users/HP/AppData/Roaming/npm/node_modules/cloudflared/lib/cloudflared.js access tcp --hostname gowa.ai-vnv.net',
          '-pw',secret,'gibran@gowa.ai-vnv.net',command]
    try:
        result=subprocess.run(args,input=json.dumps(known).encode(),stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,timeout=180)
    except subprocess.TimeoutExpired:
        raise RuntimeError('SSH transfer timed out; credentials omitted') from None
    if result.returncode:
        raise RuntimeError('SSH transfer failed (exit '+str(result.returncode)+'); credentials omitted')
    with zipfile.ZipFile(io.BytesIO(result.stdout)) as archive:
        if archive.testzip() is not None:raise RuntimeError('Downloaded archive failed integrity check')
        for item in archive.infolist():
            target=(ROOT/'site'/item.filename).resolve()
            if not target.is_relative_to((ROOT/'site').resolve()):
                raise RuntimeError('Invalid archive path')
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_suffix(target.suffix+'.tmp')
            temporary.write_bytes(archive.read(item));temporary.replace(target)
    report=json.loads((ROOT/'site/data.json').read_text())
    if push:
        git('add','--','site')
        changed=git('diff','--cached','--name-only').stdout.strip()
        if changed:
            git('commit','-m',f"Update journal experiment: {report['completed']}/100 flights, {report['videos']} replays")
            git('push','origin','main')
    print(datetime.now(timezone.utc).isoformat(),json.dumps({k:report.get(k) for k in ('phase','completed','videos','error','running')}),flush=True)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--no-push',action='store_true')
    args=parser.parse_args()
    while True:
        try:
            report=sync(not args.no_push)
            if not args.watch or report['phase'] in ('complete','incomplete','interrupted'):
                return 0 if report['phase'] not in ('incomplete','interrupted') else 1
        except Exception as error:
            # Do not emit subprocess command arguments: they can contain credentials.
            print(datetime.now(timezone.utc).isoformat(),'Sync error:',type(error).__name__,flush=True)
            if not args.watch:raise SystemExit(1)
        time.sleep(300)

if __name__=='__main__':
    raise SystemExit(main())

