"""맥에서 원래 whisper-small부터 학습한다. 규칙은 train/rules.json, 자료 순서와 섞는 계획은 core/packs.py에 있다.

  python train/train.py --run frozen --arm frozen --max-steps 900
  python train/train.py --choose frozen slow      두 실행의 best를 규칙대로 비교해 work/chosen.json에 적는다
  python train/train.py --run @chosen --arm @chosen       고른 것을 이어서 끝까지 한다
메모리를 줄이려고 묶음 8을 --micro개씩 나눠 계산한다. 손실을 묶음 전체의 토큰 수로 나누고 SpecAugment도 묶음 단위로 먼저 하므로 기울기는 나누지 않은 것과 같다(반올림 차이 제외).
SIGTERM을 받으면 하던 걸음을 버리고 마지막으로 끝낸 걸음을 저장한 뒤 코드 75로 끝난다. 0은 끝남, 그 밖은 오류다."""
import argparse, hashlib, json, math, os, random, shutil, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
START = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
sys.path.insert(0, f"{TOP}/core")
WORK = os.environ.get("STT_WORK") or f"{TOP}/work"
p = argparse.ArgumentParser()
p.add_argument("--run"); p.add_argument("--arm"); p.add_argument("--rules", default="rules")
p.add_argument("--choose", nargs=2); p.add_argument("--max-steps", type=int, default=0)
p.add_argument("--micro", type=int, default=2); p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
p.add_argument("--checkpointing", action="store_true", help="중간값을 버리고 다시 계산해 메모리를 더 줄인다. 결과는 같고 느려진다")
p.add_argument("--trim", action="store_true", help="걸음마다 안 쓰는 GPU 메모리를 돌려준다. 결과는 같다")
p.add_argument("--device", default="mps"); p.add_argument("--work", default=WORK); p.add_argument("--base", default=f"{WORK}/base", help="원래 whisper-small 폴더")
p.add_argument("--save-minutes", type=float, default=15); p.add_argument("--eval-batch", type=int, default=8); p.add_argument("--log-steps", type=int, default=10)
p.add_argument("--limit", type=int, default=0, help="시험용"); p.add_argument("--set", nargs="*", default=[], help="시험용: 규칙 값을 바꾼다. 예: eval_steps=2")
p.add_argument("--stop-after-micro", type=int, default=0, help="시험용: 이만큼 계산한 뒤 스스로 SIGTERM을 보낸다")
a = p.parse_args()
os.environ["STT_WORK"] = a.work
from common import read_jsonl

with open(f"{HERE}/{a.rules}.json", encoding="utf-8") as f:
    RULES = json.load(f)
LOG = f"{a.work}/results/train_log.jsonl"
if a.choose:
    best = {}
    for run in a.choose:
        rows = [r for r in read_jsonl(LOG) if r["run"] == run]
        assert rows[-1]["kind"] == "stop", f"{run}이 아직 끝나지 않았다"
        ok = "기준에" not in rows[-1]["why"] and "일반 음성이" not in rows[-1]["why"]
        best[run] = [r for r in rows if r["kind"] == "valid"][-1]["best"] | dict(ok=ok, arm=rows[-1]["arm"])
    left = {r: b for r, b in best.items() if b["ok"]}
    if not left:
        sys.exit(f"두 설정 모두 기준에 못 미쳤다: {best}")
    low = min(b["best"] for b in left.values())
    near = [r for r, b in left.items() if b["best"] - low < 0.3]
    pick = next((r for r in near if left[r]["arm"] == "frozen"), min(left, key=lambda r: left[r]["best"]))
    with open(f"{a.work}/chosen.json", "w") as f:
        json.dump(dict(run=pick, arm=left[pick]["arm"], best=best), f, ensure_ascii=False, indent=1)
    print("고른 것", pick, best)
    sys.exit(0)
if "@chosen" in (a.run, a.arm):
    c = json.load(open(f"{a.work}/chosen.json"))
    a.run, a.arm = c["run"], c["arm"]

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from packs import Mixer, Sounds, join, load_rows
from score import report, transcribe

C = {k: v for k, v in RULES.items() if k.isascii() and k not in ("arms", "held_out_script")} | RULES["arms"][a.arm]
for x in a.set:
    k, v = x.split("=", 1)
    C[k] = type(C[k])(v)
GATES = sorted((int(x.split(":")[0]), float(x.split(":")[1])) for x in C["gates"].split(",") if x)
DEV, KIND = a.device, dict(fp32=None, bf16=torch.bfloat16, fp16=torch.float16)[a.dtype]
CKPT, BEST, HEARD = f"{a.work}/ckpt/{a.run}", f"{a.work}/best/{a.run}", f"{a.work}/results/{a.run}_heard.jsonl"
os.makedirs(f"{a.work}/results", exist_ok=True)
stop = []
for s in (signal.SIGTERM, signal.SIGINT):
    signal.signal(s, lambda n, f: stop.append(f"신호 {n}"))
random.seed(C["seed"]); np.random.seed(C["seed"]); torch.manual_seed(C["seed"])


class Pause(Exception):
    pass


def write_log(kind, **k):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(run=a.run, arm=a.arm, kind=kind, time=time.strftime("%F %T"), **k), ensure_ascii=False) + "\n")
    print(f"[{(time.time() - START) / 60:.1f}분]", kind, json.dumps(k, ensure_ascii=False), flush=True)


def made_with():
    """어떤 코드, 규칙, 시작 모델로 돌았는지. 시작할 때마다 학습 기록에 남긴다."""
    git = lambda *x: subprocess.run(["git", "-C", TOP, *x], capture_output=True, text=True).stdout.strip()
    h = hashlib.sha256()
    with open(f"{a.base}/model.safetensors", "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    with open(f"{HERE}/{a.rules}.json", "rb") as f:
        rules = hashlib.md5(f.read()).hexdigest()
    return dict(commit=git("rev-parse", "HEAD"), changed=git("status", "--short"), rules_md5=rules, base_sha256=h.hexdigest())


def auto():
    return torch.autocast(DEV, dtype=KIND, enabled=KIND is not None)


# ---- 자료
own = load_rows(C["own"])
assert len(own) == len(read_jsonl(f"{a.work}/meta/own_train.jsonl")), "학습 목록이 다르다"
own = own[:a.limit or None]
general = [r for r in load_rows(C["general_pack"]) if r["set"] in C["sources"].split(",")]
rows, where = own + general, (Sounds(C["own"]), Sounds(C["general_pack"]))
processor = WhisperProcessor.from_pretrained(a.base, language="ko", task="transcribe")
tok = processor.tokenizer
prefix, eos = tok.convert_tokens_to_ids(["<|ko|>", "<|transcribe|>", "<|notimestamps|>"]), tok.eos_token_id
size = [len(x) for x in tok([" " + r["text"] for r in rows], add_special_tokens=False).input_ids]
mixer = Mixer(own, general, size, C["seed"], C["cap"], C["general"], alone=C["alone"], max_sec=C["max_sec"], speaker_cap=C["speaker_cap"])
config = C | dict(dtype=a.dtype, limit=a.limit, data=hashlib.md5("\n".join(r["id"] + r["text"] for r in rows).encode()).hexdigest())
STEP = C["batch"] * C["accum"]


def plan(e):
    items = mixer.epoch(e)
    return items[:len(items) // STEP * STEP]


def load(items):
    """묶음 하나: (소리 특징, 소리 길이 표시, 정답들)."""
    waves, labels = [], []
    for ids, gaps in items:
        waves.append(join([where["set" in rows[i]](rows[i]) for i in ids], gaps))
        labels.append(prefix + tok(" ".join(rows[i]["text"] for i in ids), add_special_tokens=False).input_ids + [eos])
        assert len(labels[-1]) <= 448 and len(waves[-1]) <= 30 * 16000
    x = processor.feature_extractor(waves, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    return x.input_features, x.attention_mask, labels


parts = {}
for r in sorted(load_rows(C["dev_pack"]), key=lambda r: r["sec"]):
    parts.setdefault(r["part"], []).append(r)
if a.limit:
    parts = {k: v[:6] for k, v in parts.items()}
    parts["dev"][0]["in_test"] = False
dev_sounds = Sounds(C["dev_pack"])

# ---- 모델
model = WhisperForConditionalGeneration.from_pretrained(a.base, dtype=torch.float32)
model.config.mask_time_prob, model.config.mask_time_length = C["spec"], 10
model.config.mask_feature_prob, model.config.mask_feature_length = C["spec"], 10
model.config.apply_spec_augment = False                    # 아래에서 묶음 단위로 직접 한다
if a.checkpointing:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
model.to(DEV)
inner = {id(q) for q in model.model.decoder.parameters()}
if not C["decoder_lr"]:
    for q in model.model.decoder.parameters():
        q.requires_grad_(False)
named = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
groups = [dict(params=[q for _, q in named if (q.ndim > 1) == big and (id(q) in inner) == dec], weight_decay=0.01 * big, lr=C["lr"] * (C["decoder_lr"] if dec else 1))
          for dec in (False, True) for big in (True, False)]
opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=C["lr"])
total = C["total_steps"]
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, C["warmup"]), max(0.05, (total - s) / max(1, total - C["warmup"]))))
scaler = torch.amp.GradScaler(DEV, enabled=a.dtype == "fp16")
st = dict(step=0, epoch=0, at=0, best=None, best_step=None, bad=0, finished=None, examples=0, pending=True, losses=[], seconds=0.0)


def get_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), mps=torch.mps.get_rng_state() if DEV == "mps" else None)


def set_rng(r):
    random.setstate(r["python"]); np.random.set_state(r["numpy"]); torch.set_rng_state(r["torch"])
    if r["mps"] is not None and DEV == "mps":
        torch.mps.set_rng_state(r["mps"])


def folder(parent, fill):
    """다 쓴 뒤에 이름을 바꾸고, 그다음 옛것을 지운다. 디스크가 빠듯해 하나만 남긴다."""
    if shutil.disk_usage(a.work).free < 11e9 and DEV == "mps":
        raise SystemExit("디스크 여유가 모자라 저장하지 않고 멈춘다. 마지막 체크포인트는 그대로 있다")
    d = f"{parent}/step_{st['step']:06d}"
    shutil.rmtree(d + ".tmp", ignore_errors=True)
    os.makedirs(d + ".tmp")
    fill(d + ".tmp")
    with open(d + ".tmp/DONE.json", "w") as f:
        json.dump({n: os.path.getsize(f"{d}.tmp/{n}") for n in os.listdir(d + ".tmp") if n != "DONE.json"}, f)
    if os.path.exists(d):
        os.rename(d, d + ".old")
    os.rename(d + ".tmp", d)
    for x in os.listdir(parent):
        if x != os.path.basename(d):
            shutil.rmtree(f"{parent}/{x}")


def complete(parent):
    out = []
    for x in sorted(os.listdir(parent), reverse=True) if os.path.isdir(parent) else []:
        try:
            ok = x[-4:] != ".tmp" and all(os.path.getsize(f"{parent}/{x}/{n}") == z for n, z in json.load(open(f"{parent}/{x}/DONE.json")).items())
        except (OSError, ValueError):
            ok = False
        out += [f"{parent}/{x}"] if ok else []
    return out


def save(rng):
    """얼린 디코더는 시작 모델과 같으므로 학습하는 가중치만 저장한다."""
    def fill(d):
        torch.save({n: q.detach().cpu() for n, q in named}, f"{d}/model.pt")
        torch.save(opt.state_dict(), f"{d}/optim.pt")
        torch.save(dict(st=st, sched=sched.state_dict(), scaler=scaler.state_dict(), rng=rng, config=config), f"{d}/state.pt")
    t = time.time()
    folder(CKPT, fill)
    print(f"저장 {st['step']}스텝 {time.time() - t:.1f}초", flush=True)


for d in complete(CKPT)[:1]:
    s = torch.load(f"{d}/state.pt", map_location="cpu", weights_only=False)
    if s["config"] != config:
        sys.exit(f"설정이 다르다. --run을 바꾼다: { {k: (v, config.get(k)) for k, v in s['config'].items() if v != config.get(k)} }")
    kept = torch.load(f"{d}/model.pt", map_location="cpu")
    with torch.no_grad():
        for n, q in named:
            q.copy_(kept[n])
    opt.load_state_dict(torch.load(f"{d}/optim.pt", map_location="cpu"))
    sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"]); st = s["st"]; set_rng(s["rng"])
    del kept, s
    print("이어서 시작", os.path.basename(d), flush=True)
for path in (LOG, HEARD):                                  # 저장한 뒤에 적힌 것은 다시 만들어진다
    if os.path.exists(path):
        keep = [r for r in read_jsonl(path) if r.get("run", a.run) != a.run or r.get("step", 0) < st["step"] or (r.get("step", 0) == st["step"] and (path == HEARD or r["kind"] != "stop" and (r["kind"] != "valid" or not st["pending"])))]
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
if st["finished"] or (a.max_steps and st["step"] >= a.max_steps and not st["pending"]):
    print("이미 끝났다:", st["finished"] or st["step"])
    if not st["finished"]:
        write_log("stop", step=st["step"], why="정한 스텝까지 함", best=st["best"], best_step=st["best_step"])
    sys.exit(0)


# ---- 검증. 묶음마다 받아쓴 것을 남겨 끊겨도 이어서 잰다

def validate():
    t, step = time.time(), st["step"]
    done = {}
    for r in read_jsonl(HEARD) if os.path.exists(HEARD) else []:
        if r["step"] == step:
            done[r["weight"], r["part"], r["id"]] = r
    model.eval()
    scores, kept = {}, None

    def listen(part, weight):
        out = []
        for i in range(0, len(parts[part]), a.eval_batch):
            some = parts[part][i:i + a.eval_batch]
            if not all((weight, part, r["id"]) in done for r in some):
                if stop:
                    raise Pause
                with auto():
                    got = transcribe(model, processor, [dev_sounds(r) for r in some])
                with open(HEARD, "a", encoding="utf-8") as f:
                    for r, (heard, capped) in zip(some, got):
                        done[weight, part, r["id"]] = x = dict(step=step, weight=weight, part=part, id=r["id"], heard=heard, capped=capped)
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
            out += [r | {k: done[weight, part, r["id"]][k] for k in ("heard", "capped")} for r in some]
        return out

    def score(weight):
        out = {k: listen(k, weight) for k in parts if k != "seen" or weight == 1.0}
        full = {k: report(v) for k, v in out.items()}
        x = {k: v["전체"]["cer"] for k, v in full.items()}
        other = report([r for r in out["dev"] if not r["in_test"]])["전체"]
        scores[weight] = dict(mean=round((x["dev"] + x["dev2"]) / 2, 3), **x, dev_other=other["cer"], dev_other_pieces=other["pieces"],
                              wer={k: v["전체"]["wer"] for k, v in full.items()}, capped=sum(v["전체"]["capped"] for v in full.values()),
                              grades={k: {g[3:]: z["cer"] for g, z in full[k].items() if g.startswith("등급")} for k in ("dev", "dev2")})
    score(1.0)
    if not step:
        st["start_general"] = scores[1.0]["general"]
    if C["mix"] and step:
        from safetensors import safe_open
        kept = [q.detach().to("cpu", copy=True) for _, q in named]
        with safe_open(f"{a.base}/model.safetensors", "pt") as f, torch.no_grad():
            for n, q in named:
                q.copy_(q * C["mix"] + f.get_tensor(n).to(DEV, torch.float32) * (1 - C["mix"]))
        try:
            score(C["mix"])
        finally:
            with torch.no_grad():
                for (_, q), b in zip(named, kept):
                    q.copy_(b)
    fair = [w for w, x in scores.items() if x["general"] <= st["start_general"] * (1 + C["general_worse"])]
    good = [w for w in fair if st["best"] is None or (scores[w]["dev"] < st["best_dev"] and scores[w]["dev2"] < st["best_dev2"])]
    if good:
        weight = min(good, key=lambda w: scores[w]["mean"])
        x = scores[weight]
        st.update(best=x["mean"], best_dev=x["dev"], best_dev2=x["dev2"], best_step=step, best_weight=weight, bad=0)
        if step:                                           # 섞지 않은 가중치를 남긴다. 섞는 비율은 끝난 뒤 정한다
            def fill(d):
                model.save_pretrained(d, state_dict={k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()})
                processor.save_pretrained(d)
                with open(f"{d}/ABOUT.json", "w", encoding="utf-8") as f:
                    json.dump(dict(run=a.run, step=step, best_weight=weight, note="섞지 않은 가중치", scores=scores), f, ensure_ascii=False)
            folder(BEST, fill)
    else:
        st["bad"] += 1
    model.train()
    low = min(x["mean"] for x in scores.values())
    loss = round(sum(st["losses"]) / len(st["losses"]), 4) if st["losses"] else None
    st["losses"] = []
    write_log("valid", step=step, best={k: st[k] for k in ("best", "best_dev", "best_dev2", "best_step", "best_weight")}, bad=st["bad"], train_loss=loss,
              gap=round(scores[1.0]["mean"] - scores[1.0]["seen"], 2), sec=round(time.time() - t, 1), scores={str(k): v for k, v in scores.items()})
    limit = [v for s, v in GATES if step >= s]
    if not step:
        pass
    elif not fair:
        st["finished"] = f"일반 음성이 나빠짐: { {w: x['general'] for w, x in scores.items()} }, 시작 {st['start_general']}"
    elif limit and st["best_dev"] > limit[-1]:
        st["finished"] = f"기준에 못 미침: {step}스텝까지 dev {st['best_dev']} > {limit[-1]}"
    elif low > st["best"] + C["worse"]:
        st["finished"] = f"검증이 나빠짐: {low} > best {st['best']} + {C['worse']}"
    elif st["bad"] >= C["patience"]:
        st["finished"] = f"검증이 {C['patience']}번 나아지지 않음"
    st["pending"] = False
    if DEV == "mps":
        torch.mps.empty_cache()


# ---- 학습

done_micro = 0


def one_step(batches):
    """한 걸음의 손실. 도중에 멈추라고 하면 기울기를 버리고 Pause를 낸다."""
    global done_micro
    acc = 0.0
    for feats, mask, labels in batches:
        model.config.apply_spec_augment = C["spec"] > 0
        feats = model.model._mask_input_features(feats, attention_mask=mask)
        model.config.apply_spec_augment = False
        tokens = sum(map(len, labels))
        for i in range(0, len(labels), a.micro):
            if stop:
                raise Pause
            part = labels[i:i + a.micro]
            n = max(map(len, part))
            y = torch.tensor([l + [-100] * (n - len(l)) for l in part])
            with auto():
                out = model(input_features=feats[i:i + a.micro].to(DEV), labels=y.to(DEV))
            loss = out.loss * sum(map(len, part)) / tokens / C["accum"]
            scaler.scale(loss).backward()
            acc += float(loss.detach())
            done_micro += 1
            if done_micro == a.stop_after_micro:
                os.kill(os.getpid(), signal.SIGTERM)
    return acc


write_log("start", step=st["step"], device=DEV, dtype=a.dtype, micro=a.micro, checkpointing=a.checkpointing, torch=torch.__version__, pieces=len(rows), pending_eval=st["pending"], **made_with())
model.train()
rng, saved, window, tick, broken, peak = get_rng(), time.time(), [], time.time(), 0, 0
try:
    if st["pending"]:
        validate()
        save(rng)
    with ThreadPoolExecutor(1) as pool:
        while not st["finished"] and not (a.max_steps and st["step"] >= a.max_steps):
            items = plan(st["epoch"])
            cut = lambda n: [items[i:i + C["batch"]] for i in range(n * C["batch"], min(len(items), n * C["batch"] + STEP), C["batch"])]
            ready = {}
            while st["at"] * C["batch"] < len(items):
                for n in (st["at"], st["at"] + C["accum"], st["at"] + 2 * C["accum"]):       # 다음 걸음의 소리를 미리 읽는다
                    if n not in ready and cut(n):
                        ready[n] = pool.submit(lambda n=n: [load(x) for x in cut(n)])
                rng = get_rng()
                began = time.time()
                value = one_step(ready.pop(st["at"]).result())
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_([q for _, q in named], 1.0)
                before = scaler.get_scale()
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if scaler.get_scale() >= before:
                    sched.step()
                st.update(step=st["step"] + 1, at=st["at"] + C["accum"], examples=st["examples"] + STEP, seconds=st["seconds"] + time.time() - began)
                st["losses"].append(value); window.append(value)
                peak = max(peak, torch.mps.driver_allocated_memory() / 1e9 if DEV == "mps" else 0)
                if a.trim and DEV == "mps":
                    torch.mps.empty_cache()
                broken = 0 if math.isfinite(value) else broken + 1
                if broken >= 5:
                    sys.exit("손실이 계속 숫자가 아니라 멈춘다")
                rng = get_rng()
                if st["step"] % a.log_steps == 0:
                    write_log("train", step=st["step"], epoch=round(st["epoch"] + st["at"] * C["batch"] / len(items), 3), loss=round(sum(window) / len(window), 5), lr=opt.param_groups[0]["lr"],
                              grad=round(float(norm), 3), per_sec=round(len(window) * STEP / (time.time() - tick), 3), gb=round(peak, 2))
                    window, tick, peak = [], time.time(), 0
                last = st["step"] >= total
                if st["step"] % C["eval_steps"] == 0 or last:
                    st["pending"] = True
                    save(rng)                              # 검증 중에 끊겨도 이 걸음부터 이어 잰다
                    validate()
                    if last and not st["finished"]:
                        st["finished"] = f"총 {total}스텝을 모두 마침"
                    save(rng)
                    saved = tick = time.time()
                if st["finished"] or (a.max_steps and st["step"] >= a.max_steps):
                    break
                if time.time() - saved > a.save_minutes * 60:
                    save(rng)
                    saved = tick = time.time()
                if stop:
                    raise Pause
            else:
                st.update(epoch=st["epoch"] + 1, at=0)
except Pause:
    t = time.time()
    opt.zero_grad(set_to_none=True)
    if not (st["pending"] and complete(CKPT)):             # 검증 중이면 시작할 때 이미 저장했다
        save(rng)
    print(f"멈춤: {stop[0]}, {st['step']}스텝, 저장까지 {time.time() - t:.1f}초", flush=True)
    sys.exit(75)
write_log("stop", step=st["step"], why=st["finished"] or "정한 스텝까지 함", best=st["best"], best_step=st["best_step"], train_hours=round(st["seconds"] / 3600, 2))
if not st["pending"]:
    save(rng)
