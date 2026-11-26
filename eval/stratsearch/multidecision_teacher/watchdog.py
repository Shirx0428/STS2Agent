from pathlib import Path
import os,sys,json,time,datetime,signal
D=Path(__file__).resolve().parent;parent=int(sys.argv[1]);C=json.loads((D/'config.json').read_text());deadline=datetime.datetime.fromisoformat(C['hard_game_deadline_hkt']).timestamp()
while True:
 if (D/'DONE').exists():break
 alive=Path(f'/proc/{parent}').exists()
 if not alive or time.time()>=deadline:
  try:active=json.loads((D/'ACTIVE.json').read_text())['active']
  except Exception:active={}
  for s,v in active.items():
   pid=int(s)
   try:
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode();wanted=' '.join(v['command'])
    # Only own session-leader game PIDs; never kill a reused/unrelated process.
    if os.getpgid(pid)==pid and ('Sts2Sim.dll' in cmd) and (('teachermulti' in cmd and str(D/'binary_teacher') in cmd) or ('play ' in cmd and v['world'].startswith('canary_'))):os.killpg(pid,signal.SIGKILL)
   except (ProcessLookupError,FileNotFoundError,PermissionError):pass
  print('watchdog: stopped owned sessions at',datetime.datetime.now().astimezone().isoformat(),flush=True);break
 time.sleep(3)
