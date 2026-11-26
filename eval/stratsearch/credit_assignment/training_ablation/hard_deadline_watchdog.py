from pathlib import Path
import time,os,signal,json,datetime,fcntl
D=Path(__file__).resolve().parent;f=(D/'WATCHDOG.lock').open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);clock=json.loads((D/'budget_clock.json').read_text());root=json.loads((D/'DRIVER_RUNNING.json').read_text())['pid'];limit=clock['training_deadline_unix']-2
(D/'WATCHDOG_RUNNING.json').write_text(json.dumps(dict(pid=os.getpid(),driver_pid=root,deadline_unix=clock['training_deadline_unix'],cutoff_hkt=datetime.datetime.fromtimestamp(limit).astimezone().isoformat(),scope='only exact validated descendants of this owned driver, never WSL bash/ancestors; exit immediately if TRAIN_DONE exists'),indent=2))
while time.time()<limit:
 if(D/'TRAIN_DONE').exists() or not Path(f'/proc/{root}').exists():
  (D/'WATCHDOG_DONE').write_text('TRAIN_DONE_OR_DRIVER_EXIT\n');raise SystemExit(0)
 time.sleep(min(5,max(.01,limit-time.time())))
if(D/'TRAIN_DONE').exists():raise SystemExit(0)
# Enumerate only the driver-owned descendant tree; validate Linux starttime before each exact-PID kill.
records={}
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:s=(p/'stat').read_text().split(') ',1)[1].split();records[int(p.name)]=dict(ppid=int(s[1]),start=s[19])
 except (OSError,IndexError,ValueError):continue
owned={root};desc=[]
for _ in range(8):
 fresh=[pid for pid,r in records.items() if r['ppid'] in owned and pid not in owned]
 if not fresh:break
 owned.update(fresh);desc.extend(fresh)
killed=[]
for pid in reversed(desc):
 try:
  live=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()
  if live[19]==records[pid]['start']:os.kill(pid,signal.SIGKILL);killed.append(pid)
 except ProcessLookupError:pass
 except FileNotFoundError:pass
(D/'HARD_DEADLINE_ENFORCED.json').write_text(json.dumps(dict(hkt=datetime.datetime.now().astimezone().isoformat(),killed_exact_child_pids=killed,driver_left_alive_for_summary=True,training_deadline_unix=clock['training_deadline_unix']),indent=2));(D/'WATCHDOG_DONE').write_text('HARD_CAP_ENFORCED\n')
