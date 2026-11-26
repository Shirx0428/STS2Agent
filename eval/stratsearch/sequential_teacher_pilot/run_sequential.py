
from pathlib import Path
import os, sys, json, time, datetime, hashlib, fcntl, signal, importlib.util
OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
TEACHER = REPO / "eval/stratsearch/multidecision_teacher"
assert OUT.name == "sequential_teacher_pilot" and OUT.parents[2] == REPO
sys.path.insert(0, str(TEACHER))
spec = importlib.util.spec_from_file_location("run_experiment", TEACHER / "run_experiment.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
import prepare_sequential_teacher as P
C = json.loads((OUT / "config.json").read_text())
E.D = OUT
E.R = REPO
E.C = C
E.END = datetime.datetime.fromisoformat(C["hard_game_deadline_hkt"]).timestamp()
E.DLL = TEACHER / "binary_teacher_prefix_20261117/Sts2Sim.dll"
E.OLD = REPO / "sim/bin/Release/net9.0/Sts2Sim.dll"
E.MODEL = REPO / "weights/ironclad.bin"
E.ACTIVE = {}
E.CALLS = {}
E.RESULTS = []
E.WORLDS = {}
E.STOP = False
E.START = time.time()
E.PROCS = {}
if any((OUT / name).exists() for name in ["RUNNING.json", "DONE", "FAILED", "runs"]):
    raise FileExistsError("sequential output already has run artifacts; refusing to overwrite")
if time.time() >= E.END:
    raise TimeoutError("frozen sequential deadline already expired")
lock = (OUT / "DRIVER.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
E.write(OUT / "RUNNING.json", dict(driver_pid=os.getpid(), started_hkt=E.now(), absolute_deadline=C["hard_overall_deadline_hkt"], config_sha256=hashlib.sha256((OUT / "config.json").read_bytes()).hexdigest(), mode="full_sequential_teacher_pilot", merge_with_exp12=False, max_prefix_ordinals=C["max_prefix_ordinals"]))
for rel, meta in json.loads((OUT / "protected.before.json").read_text()).items():
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == meta["sha256"]
wdlog = (OUT / "watchdog.log").open("w")
import subprocess
subprocess.Popen([sys.executable, str(OUT / "watchdog.py"), str(os.getpid())], cwd=REPO, stdout=wdlog, stderr=wdlog, start_new_session=True)

def handle(*_):
    E.kill_owned()
    raise RuntimeError("sequential pilot interrupted; owned game groups stopped")

signal.signal(signal.SIGTERM, handle)
signal.signal(signal.SIGINT, handle)
state = dict(status="RUNNING", success=False, canary_passed=False, merge_with_exp12=False, max_prefix_ordinals=C["max_prefix_ordinals"])

def body():
    canary = E.canary()
    state.update(canary_passed=True, canary_validation_scope=canary["validation_scope"], full_trajectory_verified=canary["full_trajectory_verified"], canary_id=canary.get("canary"), canary_execution_note="canary() returns after the first configured canary that reaches node1")
    print("MAIN_START", E.now(), flush=True)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=C["max_game_parents"]) as pool:
        futures = [pool.submit(P.study_world, E, row) for row in C["main_worlds"]]
        for f in concurrent.futures.as_completed(futures):
            f.result()
    expected = {row["id"] for row in C["main_worlds"]}
    if set(E.WORLDS) != expected or any(w.get("status") != "complete" for w in E.WORLDS.values()):
        raise RuntimeError("not all preregistered worlds complete; no success DONE")
    state["completed_worlds"] = len(expected)

def emit(name, value):
    value.update(hkt=E.now(), worlds=E.WORLDS, ended_by_absolute_budget=time.time() >= E.END, merge_with_exp12=False, purpose="diagnostic_full_sequential_teacher_not_training")
    E.write(OUT / name, value)
    if name != "EXIT_STATUS.json":
        print(name, E.now(), flush=True)

from canary_checks import guarded_execution
guarded_execution(body, [("kill_owned", E.kill_owned), ("progress", E.progress), ("summarize", E.summarize)], emit, state)
