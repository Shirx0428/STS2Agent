import os,time,datetime,subprocess,signal
from pathlib import Path
root=Path('/home/shi/project/sts2ai/eval/stratsearch'); os.chdir(root)
out=root/'v3/cmp_k3n8h2'
deadline=datetime.datetime(2026,11,16,21,19,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()
print('watch deadline Hong Kong 2026-11-16 21:19 driver=416',flush=True)
while not (out/'DONE').exists() and time.time()<deadline:
    time.sleep(min(15,max(0.1,deadline-time.time())))
if not (out/'DONE').exists():
    # Exact process tree belonging to this driver only; never touch training or other jobs.
    try: cmd=Path('/proc/416/cmdline').read_bytes()
    except FileNotFoundError: cmd=b''
    if b'run_triple.sh' in cmd:
        ps=subprocess.check_output(['ps','-eo','pid=,ppid='],text=True)
        pairs=[tuple(map(int,l.split())) for l in ps.splitlines()]
        tree={416}
        while True:
            new={pid for pid,ppid in pairs if ppid in tree}-tree
            if not new: break
            tree|=new
        # Stop parents before killing to prevent new descendants at the cutoff.
        for pid in tree:
            try: os.kill(pid,signal.SIGSTOP)
            except ProcessLookupError: pass
        for pid in sorted(tree,reverse=True):
            try: os.kill(pid,signal.SIGKILL)
            except ProcessLookupError: pass
        (out/'BUDGET_CUTOFF').write_text('Stopped exact driver tree at original deadline 21:19 Hong Kong\n')
    with (out/'summary.txt').open('w') as f:
        subprocess.run(['python3','v3/summarize_triple.py',str(out),'v3/triple24.seeds'],stdout=f,check=True)
    (out/'DONE').write_text('budget cutoff; report predetermined complete prefix only\n')
print((out/'summary.txt').read_text(),flush=True)
print('watch completed',flush=True)
