"""앱과 같은 sherpa-onnx로 받아쓰고 채점한다. 채점은 core/score.py를 그대로 쓴다. 결과는 work/results/mobile_<이름>_<묶음>.jsonl

  python mobile/eval.py --run <run 실행 파일> --models work/mobile --enc encoder.int8pc --dec decoder.int8allpc --pack dev --part dev
  --tail  sherpa-onnx가 말 뒤에 붙이는 여백(10ms 단위)
  --pad   앱이 말 뒤에 직접 붙이는 무음(초). -1이면 29.4초까지 채운다. 출력 한도(초당 6토큰)를 늘리는 데도 쓰인다
"""
import argparse, json, os, struct, subprocess, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{os.path.dirname(HERE)}/core")
from common import ROOT, SR
from packs import Sounds, load_rows
from score import report
sys.path.insert(0, HERE)
from bytetokens import decode

p = argparse.ArgumentParser()
for k in ("run", "models", "enc", "dec", "pack"):
    p.add_argument(f"--{k}", required=True)
p.add_argument("--part"); p.add_argument("--sentence")
p.add_argument("--tail", type=int, default=1000); p.add_argument("--pad", type=float, default=0)
p.add_argument("--threads", type=int, default=4); p.add_argument("--limit", type=int)
a = p.parse_args()
KEEP = ("id", "text", "text_verbatim", "grade", "kind", "sentence", "sec", "speaker", "script")
name = f"{a.enc}_{a.dec}_t{a.tail}_p{a.pad:g}".replace("encoder.", "e-").replace("decoder.", "d-")
tag, sounds = "_".join(x for x in (a.pack, a.part, a.sentence) if x), Sounds(a.pack)
out, rows = f"{ROOT}/results/mobile_{name}_{tag}.jsonl", sorted((r for r in load_rows(a.pack) if a.part in (None, r.get("part")) and a.sentence in (None, r.get("sentence"))), key=lambda r: r["id"])
if a.limit:
    rows = rows[::len(rows) // a.limit][:a.limit]
assert not os.path.exists(out), out
os.makedirs(os.path.dirname(out), exist_ok=True)
m = os.path.abspath(a.models)
q = subprocess.Popen([a.run, f"{m}/{a.enc}.onnx", f"{m}/{a.dec}.onnx", f"{m}/tokens.bytes.txt", str(a.tail), str(a.threads)],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
done, took = [], 0
for r in rows:
    w = sounds(r)
    zeros = int(a.pad * SR) if a.pad >= 0 else max(0, int(29.4 * SR) - len(w))
    q.stdin.write(struct.pack("i", len(w) + zeros) + w.tobytes() + bytes(4 * zeros)); q.stdin.flush()
    sec, heard = q.stdout.readline().decode().rstrip("\n").split("\t", 1)
    took += float(sec)
    done.append({k: r.get(k) for k in KEEP} | dict(heard=decode(heard).strip(), capped=False, took=float(sec)))
q.stdin.close(); assert q.wait() == 0
if not a.limit:
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in done)
v = report(done)
print(name, tag, len(done), "조각 CER", v["전체"]["cer"], "WER", v["전체"]["wer"], "| 등급", *(v[f"등급 {g}"]["cer"] for g in "123" if f"등급 {g}" in v),
      f"| 평균 {took / len(done):.2f}초, 음성 길이의 {took / sum(r['sec'] for r in rows):.3f}배", flush=True)
