"""맥이 쉴 때만 정해 둔 일을 차례로 돌린다.

  python train/idle.py --check          지금 상태와 시작할 수 없는 이유만 보여 준다
  python train/idle.py train/jobs.json        일을 돌린다. 여러 번 끊겨도 같은 명령으로 이어진다
  python train/idle.py train/jobs.json --now  맥을 쓰는 중에도 돌린다. 전원, 온도, 메모리, 디스크 조건만 본다
jobs.json: [{"name": "frozen900", "cmd": ["…"]}, …]. cmd의 첫 "python"은 이 파일을 돌린 파이썬으로 바꾼다. 끝난 일은 work/done.json에 남는다.
시작: 입력이 10분 없고, 전원이 연결되고, 메모리·온도 압박이 없고, 무거운 작업이 없고, 영상처럼 화면을 켜 두는 앱이 없을 때. 1분 동안 계속 그래야 한다.
멈춤: 입력이 생기면 바로(3초마다 확인). 전원 분리, 압박, 무거운 작업, 디스크 부족에도 멈춘다. SIGTERM을 보내고 90초 안에 안 끝나면 강제로 끝낸다."""
import argparse, json, os, re, shutil, signal, subprocess, sys, time

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("STT_WORK") or f"{TOP}/work"
HEAVY = re.compile(r"gradle|kotlin.*daemon|xcodebuild|/clang|swift-frontend|/ld\b|qemu-system|emulator64|ffmpeg|evaluate/decode\.py|convert|export.*onnx|cmake|ninja|cargo|rustc|node .*build", re.I)
p = argparse.ArgumentParser()
p.add_argument("jobs", nargs="?"); p.add_argument("--check", action="store_true")
p.add_argument("--now", action="store_true", help="입력, 다른 작업, 화면을 켜 두는 앱을 보지 않는다")
p.add_argument("--idle-minutes", type=float, default=10); p.add_argument("--free-gb", type=float, default=12, help="시작할 때 필요한 디스크 여유. 돌 때는 9GB 아래면 멈춘다")
a = p.parse_args()


def out(*c):
    try:
        return subprocess.run(c, capture_output=True, text=True, timeout=15).stdout
    except subprocess.TimeoutExpired:
        return ""


def idle_seconds():
    m = re.search(r'"HIDIdleTime" = (\d+)', out("ioreg", "-r", "-c", "IOHIDSystem", "-d", "1"))
    return int(m[1]) / 1e9 if m else 0


def screen_on():
    """영상 재생이나 화상 회의처럼 화면을 켜 두는 앱이 있는지. 늘 켜 두는 용도의 앱은 세지 않는다."""
    lines = [l for l in out("pmset", "-g", "assertions").splitlines() if re.search(r"pid \d+\(.*(PreventUserIdleDisplaySleep|NoDisplaySleepAssertion) named", l)]
    return any(not re.search(r"\((Amphetamine|caffeinate)\)", l) for l in lines)


def number(text):
    m = re.search(r"(\d+)\s*$", text.strip())
    return int(m[1]) if m else 9


def look(child=None):
    """(상태, 걸리는 이유들). 우리 일의 프로세스는 빼고 센다."""
    mine, busy, heavy = {os.getpid(), child}, 0.0, []
    rows = [l.split(None, 3) for l in out("ps", "-A", "-o", "pid=,ppid=,%cpu=,command=").splitlines()]
    rows = [(int(x[0]), int(x[1]), float(x[2]), x[3]) for x in rows if len(x) == 4]
    for _ in range(4):
        mine |= {i for i, up, *_ in rows if up in mine and up}
    for i, up, cpu, cmd in rows:
        if i in mine or "WindowServer" in cmd or cmd.startswith("ps "):
            continue
        busy += cpu
        if cpu > 25 and (HEAVY.search(cmd[:300]) or cpu > 80):
            heavy.append(f"{os.path.basename(cmd.split()[0])}({cpu:.0f}%)")
    s = dict(idle=idle_seconds(), power="AC Power" in out("pmset", "-g", "batt"), memory=number(out("sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
             heat=number(out("notifyutil", "-g", "com.apple.system.thermalpressurelevel")), others=round(busy), heavy=heavy,
             screen=screen_on(), free=shutil.disk_usage(TOP).free / 1e9)
    if a.now:
        s.update(idle=1e9, others=0, heavy=[], screen=False)
    return s


def why_not_start(s):
    return [t for bad, t in ((s["idle"] < a.idle_minutes * 60, f"입력이 {s['idle'] / 60:.0f}분 전"), (not s["power"], "전원 분리"), (s["memory"] > 1, f"메모리 압박 {s['memory']}"),
                             (s["heat"] > 1, f"온도 압박 {s['heat']}"), (bool(s["heavy"]), f"무거운 작업 {s['heavy']}"), (s["others"] > 150, f"다른 작업 CPU {s['others']}%"),
                             (s["screen"], "화면을 켜 두는 앱"), (s["free"] < a.free_gb, f"디스크 {s['free']:.0f}GB")) if bad]


def why_stop(s, held):
    """바로 멈출 이유와, 30초 넘게 이어져야 멈출 이유를 나눈다."""
    now = [t for bad, t in ((s["idle"] < 15, "사용자가 돌아옴"), (not s["power"], "전원 분리"), (s["memory"] >= 4, "메모리 위험"), (s["heat"] >= 3, "온도 위험"), (s["free"] < 9, "디스크 부족")) if bad]
    slow = [t for bad, t in ((s["memory"] >= 2, "메모리 압박"), (bool(s["heavy"]), f"무거운 작업 {s['heavy']}"), (s["screen"], "화면을 켜 두는 앱")) if bad]
    held[0] = (held[0] or time.time()) if slow else 0
    return now or (slow if held[0] and time.time() - held[0] > 30 else [])


def say(*x):
    print(time.strftime("%m-%d %T"), *x, flush=True)


running = []


def quit(*_):
    """이 실행기를 끄면 학습도 저장하고 끝나게 한다."""
    for c in running:
        os.killpg(c.pid, signal.SIGTERM)
        try:
            c.wait(90)
        except subprocess.TimeoutExpired:
            os.killpg(c.pid, signal.SIGKILL)
    os._exit(0)


def main():
    signal.signal(signal.SIGTERM, quit); signal.signal(signal.SIGINT, quit)
    if a.check or not a.jobs:
        s = look()
        print(s, "\n시작할 수 없는 이유:", why_not_start(s) or "없음")
        return 0
    os.makedirs(WORK, exist_ok=True)
    lock = f"{WORK}/idle.pid"
    if os.path.exists(lock) and out("ps", "-o", "command=", "-p", open(lock).read().strip()).find("idle.py") >= 0:
        sys.exit("이미 돌고 있다")
    open(lock, "w").write(str(os.getpid()))
    jobs, path, errors, last = json.load(open(a.jobs)), f"{WORK}/done.json", 0, None
    while True:
        done = json.load(open(path)) if os.path.exists(path) else []
        job = next((j for j in jobs if j["name"] not in done), None)
        if not job:
            say("모두 끝남")
            return 0
        good = 0
        while good < 4:
            why = why_not_start(look())
            if why != last:
                say("기다림:" if why else "조건이 맞음, 1분 동안 확인", *why)
                last = why
            good = 0 if why else good + 1
            time.sleep(15)
        last = None
        with open(f"{WORK}/{job['name']}.log", "a") as log:
            child = subprocess.Popen([sys.executable if x == "python" else x for x in job["cmd"]], cwd=TOP, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        subprocess.Popen(["caffeinate", "-is", "-w", str(child.pid)], start_new_session=True)      # 따로 띄워야 멈출 때 저장이 끝날 때까지 기다릴 수 있다
        running.append(child)
        say("시작", job["name"], child.pid)
        held, told = [0], 0
        while child.poll() is None:
            time.sleep(3)
            why = why_stop(look(child.pid), held)
            if why and not told:
                say("멈추라고 함:", *why)
                told = time.time()
                os.killpg(child.pid, signal.SIGTERM)
            if told and time.time() - told > 90 and child.poll() is None:
                say("90초 안에 끝나지 않아 강제로 끝낸다")
                os.killpg(child.pid, signal.SIGKILL)
        took = f"{time.time() - told:.0f}초 뒤" if told else ""
        running.clear()
        code = child.returncode
        say("끝", job["name"], "코드", code, took)
        if code == 0:
            errors = 0
            with open(path, "w") as f:
                json.dump(done + [job["name"]], f)
        elif not told:
            errors += 1
            if errors >= 3:
                say("오류가 3번 이어져 멈춘다. 기록을 확인한다")
                return 1
            time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
