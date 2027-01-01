"""긴 녹음을 정답과 맞춰 3~20초(최대 30초) 조각으로 자른다. 다시 실행하면 이어서 한다.

  python prepare/segment.py --test   파일 5개만 처리해 segments_test/에 저장
  python prepare/segment.py          40분 동안 처리해 segments/에 저장
"""
import argparse, hashlib, io, json, os, queue, shutil, statistics, subprocess, sys, tarfile, threading, time, traceback, unicodedata

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from common import ROOT, SR, is_hangul, load_labels, parse_words, read_jsonl, syllable_distance
from align import GARBAGE, align, cut, word_times

MODEL = "kresnik/wav2vec2-large-xlsr-korean"          # Apache-2.0, 음절 단위 한국어 CTC
REVISION = "629c9a3501c10ba128bf3fa1eebb12af3be03f61"
HOP = 320 / SR
CORE, CONTEXT = 24 * SR, 2 * SR                        # 24초씩 계산하고 앞뒤 2초를 문맥으로 붙인다
FLOOR_BY_GRADE = {"1": -3.5, "2": -4.5, "3": -6.0}     # 발음이 나쁜 등급은 점수가 낮게 나오므로 기준을 낮춘다
START = time.time()


def log(*a):
    print(f"[{(time.time() - START) / 60:5.1f}분]", *a, flush=True)


def decode(path):
    """헤더에 길이가 없는 FLAC도 있어 ffmpeg로 푼다. 16kHz 16비트 그대로라 값이 바뀌지 않는다."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                       capture_output=True)
    if r.returncode or len(r.stdout) < SR:
        raise RuntimeError("음성을 풀지 못함: " + r.stderr.decode(errors="replace")[-200:])
    return np.frombuffer(r.stdout, np.int16)


def nfc(text):
    return unicodedata.normalize("NFC", text)


def sources():
    """{키: 음성 경로}. 키는 정답 목록의 <폴더>__<파일 이름>과 같다."""
    folder = f"{ROOT}/audio_flac"
    return {nfc(f)[:-5]: f"{folder}/{f}" for f in os.listdir(folder) if f.endswith(".flac")}


class Acoustic:
    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC
        self.torch = torch
        self.vocab = json.load(open(hf_hub_download(MODEL, "vocab.json", revision=REVISION), encoding="utf-8"))
        self.names = {v: k for k, v in self.vocab.items()}
        self.gpu = torch.cuda.is_available()
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL, revision=REVISION,
                                                    dtype=torch.float16 if self.gpu else torch.float32).eval()
        self.model.to("cuda" if self.gpu else "cpu")
        self.blank = self.vocab["[PAD]"]
        self.others = [i for k, i in self.vocab.items() if is_hangul(k[0])]
        self.syllables = [k for k in self.vocab if is_hangul(k[0])]
        self.near = {}

    def neighbours(self, ch):
        """같은 글자와 발음이 비슷한 글자들. 어휘에 없는 글자와 달라진 발음을 받아 준다."""
        if ch not in self.near:
            near = sorted((syllable_distance(ch, s), s) for s in self.syllables)
            top = [(d, s) for d, s in near if d <= 1.0][:6] or near[:1]
            self.near[ch] = [(self.vocab[s], -1.5 * d) for d, s in top]
        return self.near[ch]

    def __call__(self, pcm, chars, batch):
        """(정답 글자별 점수, 빈칸 점수, 정답 밖의 말 점수, 그대로 받아쓴 글자)"""
        torch, device = self.torch, "cuda" if self.gpu else "cpu"
        count = max(1, -(-len(pcm) // CORE))
        padded = np.concatenate([np.zeros(CONTEXT, np.int16), pcm, np.zeros(count * CORE - len(pcm) + CONTEXT + 400, np.int16)])
        frames, first = CORE // 320, CONTEXT // 320
        emit = np.empty((count * frames, len(chars)), np.float32)
        blank, garbage = np.empty(count * frames, np.float32), np.empty(count * frames, np.float32)
        greedy = np.empty(count * frames, np.int32)
        near = [self.neighbours(c) for c in chars]
        with torch.inference_mode():
            for b in range(0, count, batch):
                n = min(batch, count - b)
                x = np.stack([padded[(b + i) * CORE:(b + i) * CORE + CORE + 2 * CONTEXT + 400] for i in range(n)])
                x = torch.from_numpy(x.astype(np.float32)).to(device)
                x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 30.0)
                y = self.model(x.to(self.model.dtype)).logits[:, first:first + frames].float().log_softmax(-1)
                y = y.reshape(-1, y.shape[-1])
                at = slice(b * frames, (b + n) * frames)
                blank[at] = torch.logaddexp(y[:, self.blank], y[:, self.vocab["|"]]).cpu().numpy()
                garbage[at] = (y[:, self.others].amax(1) + GARBAGE).cpu().numpy()
                greedy[at] = y.argmax(1).cpu().numpy()
                cols = [torch.stack([y[:, i] + p for i, p in group]).amax(0) for group in near]
                emit[at] = torch.stack(cols, 1).cpu().numpy()
        end = max(1, len(pcm) // 320)
        return emit[:end], blank[:end], garbage[:end], greedy[:end]

    def text(self, ids):
        out, last = "", -1
        for i in ids:
            if i != last and i != self.blank:
                out += {"|": " ", "[UNK]": "?"}.get(self.names[int(i)], self.names[int(i)])
            last = i
        return " ".join(out.split())


def join(words, key):
    return " ".join(w["orth"] for w in words if key(w))


def process(row, pcm, acoustic, batch, tar):
    import soundfile
    words = parse_words(row["text"])
    text = "".join(w["spoken"] for w in words)
    chars = sorted(set(text))
    column = {c: i for i, c in enumerate(chars)}
    emit, blank, garbage, greedy = acoustic(pcm, chars, batch)
    ends, k = [], 0
    for w in words:                                    # 문장 부호가 없는 낱말 목록은 낱말 단위로 건너뛸 수 있게 한다
        k += len(w["spoken"])
        ends.append((k, w["end"]))
    plain = sum(e for _, e in ends) * 25 < len(words)
    limits = [k for k, e in ends if e or plain] or [k]
    if limits[-1] != len(text):
        limits.append(len(text))
    spans, filler = align(emit, blank, garbage, [column[c] for c in text], limits)
    times = word_times(words, spans, HOP)
    pieces = []
    for n, (a, b) in enumerate(cut(words, times)):
        t0, t1 = times[a]["start"], times[b - 1]["end"]
        before = max((t["end"] for t in times[max(0, a - 3):a] if t), default=0.0)
        after = min((t["start"] for t in times[b:b + 3] if t), default=len(pcm) / SR)
        t0, t1 = max(0.0, t0 - min(0.2, max(0, t0 - before) / 2)), min(len(pcm) / SR, t1 + min(0.25, max(0, after - t1) / 2))
        part, span = words[a:b], slice(int(t0 / HOP), max(int(t0 / HOP) + 1, int(t1 / HOP)))
        scores = [s for t in times[a:b] for s in t["scores"]]
        chars_n = sum(len(w["spoken"]) for w in part)
        pieces.append(dict(
            id=f"{row['key']}__{n:04d}", source=row["key"], start=round(t0, 3), end=round(t1, 3), sec=round(t1 - t0, 3),
            grade=row["grade"], dir=row["dir"], speaker=row["speaker"], script=row["script"],
            text=join(part, lambda w: w["keep"]), text_verbatim=join(part, lambda w: True),
            spoken=" ".join(w["spoken"] for w in part), heard=acoustic.text(greedy[span]),
            score=round(statistics.fmean(scores), 3), weak=round(sum(s < -5 for s in scores) / len(scores), 3),
            missing=sum(t["missing"] for t in times[a:b]), extra=round(float(filler[span].mean()), 3),
            cps=round(chars_n / (t1 - t0), 2), unsure=sum(w["unsure"] for w in part)))
    if pieces:
        middle = statistics.median(p["score"] for p in pieces)
        spread = statistics.median(abs(p["score"] - middle) for p in pieces)
        limit = max(FLOOR_BY_GRADE[row["grade"]], middle - 4 * max(spread, 0.3))
        for p in pieces:
            why = [name for name, bad in (("score", p["score"] < limit), ("rate", not 0.7 <= p["cps"] <= 9.5),
                                          ("extra", p["extra"] > 0.15), ("missing", p["missing"] * 5 > len(p["spoken"])),
                                          ("length", not 0.5 <= p["sec"] <= 30)) if bad]
            p["quality"], p["why"] = ("low" if why else "ok"), why
            buffer = io.BytesIO()
            soundfile.write(buffer, pcm[int(p["start"] * SR):int(p["end"] * SR)], SR, format="FLAC", subtype="PCM_16")
            info = tarfile.TarInfo(p["id"] + ".flac")
            info.size = buffer.getbuffer().nbytes
            buffer.seek(0)
            tar.addfile(info, buffer)
    found = [k for k, s in enumerate(spans) if s]
    return pieces, dict(
        key=row["key"], status="ok" if pieces else "empty", audio_sec=round(len(pcm) / SR, 1),
        cut_sec=round(sum(p["sec"] for p in pieces), 1), ok_sec=round(sum(p["sec"] for p in pieces if p["quality"] == "ok"), 1),
        chars=len(text), aligned=len(found), reached=round((found[-1] + 1) / len(text), 3) if found else 0,
        truncated=bool(found) and found[-1] + 1 < len(text) * 0.95,
        score=round(statistics.fmean(p["score"] for p in pieces), 3) if pieces else None, pieces=len(pieces))


def save(work, out, name, manifest, files, tar):
    """묶음과 목록을 먼저 옮기고 완료 표시(files.json)를 마지막에 옮긴다. 완료 표시가 없는 묶음은 쓰지 않는다."""
    tar.close()
    with open(f"{work}/{name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest)
    json.dump(files, open(f"{work}/{name}.files.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for end in (".tar", ".jsonl", ".files.json"):
        source, target = f"{work}/{name}{end}", f"{out}/{name}{end}"
        shutil.copyfile(source, target + ".part")
        if os.path.getsize(target + ".part") != os.path.getsize(source):
            raise RuntimeError("저장 크기가 다름: " + name + end)
        os.replace(target + ".part", target)
        os.remove(source)
    log("저장", name, "조각", len(manifest))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--minutes", type=float, default=40)
    p.add_argument("--megabytes", type=int, default=250, help="조각 묶음 하나의 크기")
    p.add_argument("--every", type=float, default=8, help="크기가 안 차도 이만큼(분) 지나면 저장")
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    out, work = f"{ROOT}/{'segments_test' if a.test else 'segments'}", f"{ROOT}/segments_tmp"
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    done, failed = set(), {}
    for name in os.listdir(out):
        if name.endswith(".files.json"):
            for f in json.load(open(f"{out}/{name}", encoding="utf-8")):
                if f["status"] == "error":
                    failed[f["key"]] = failed.get(f["key"], 0) + 1
                else:
                    done.add(f["key"])
    found = sources()
    want = {r["key"]: r for r in load_labels()}
    left = {k: r for k, r in want.items() if k not in done and failed.get(k, 0) < 2}
    # 파일 이름의 해시 순으로 돌아 도중에 멈춰도 화자와 등급이 고루 들어 있게 한다
    units = sorted(((left[k], path) for k, path in found.items() if k in left), key=lambda u: hashlib.md5(os.path.basename(u[1]).encode()).hexdigest())
    if a.test:
        units = [u for g in "123" for u in sorted((u for u in units if u[0]["grade"] == g), key=lambda u: os.path.getsize(u[1]))[:2]][:5]
    todo = len(units)
    log("음성", len(found), "/ 정답", len(want), "| 끝낸 것", len(done), "남은 것", todo)
    acoustic = Acoustic()
    log("모델 준비", "GPU" if acoustic.gpu else "CPU")
    ready, stop = queue.Queue(2), threading.Event()

    def feed():
        for r, path in units:
            try:
                item = (r, decode(path), None)
            except Exception as e:
                item = (r, None, repr(e))
            while not stop.is_set():
                try:
                    ready.put(item, timeout=1)
                    break
                except queue.Full:
                    pass
            if stop.is_set():
                return
        ready.put(None)
    threading.Thread(target=feed, daemon=True).start()

    stamp, group, total, audio, spent = time.strftime("%m%d_%H%M%S"), 0, 0, 0.0, 0.0
    manifest, files, tar, name = [], [], None, None
    while (time.time() - START) / 60 < a.minutes:
        item = ready.get()
        if item is None:
            log("남은 파일 없음")
            break
        row, pcm, error = item
        if tar is None:
            name, opened = f"seg_{stamp}_{group:03d}", time.time()
            tar = tarfile.open(f"{work}/{name}.tar", "w")
        t = time.time()
        try:
            if error:
                raise RuntimeError(error)
            pieces, info = process(row, pcm, acoustic, a.batch, tar)
        except Exception as e:
            traceback.print_exc()
            pieces, info = [], dict(key=row["key"], status="error", error=repr(e)[:300])
        manifest += pieces
        files.append(info)
        total += 1
        audio += info.get("audio_sec", 0)
        spent += time.time() - t
        log(total, f"{info.get('audio_sec')}초 조각 {len(pieces)} 점수 {info.get('score')} 도달 {info.get('reached')}",
            f"{time.time() - t:.0f}초 걸림", f"평균 {audio / max(spent, 1):.0f}배속")
        if tar.offset >= a.megabytes * 1e6 or time.time() - opened > a.every * 60:
            save(work, out, name, manifest, files, tar)
            manifest, files, tar, group = [], [], None, group + 1
    stop.set()
    if files:
        save(work, out, name, manifest, files, tar)
    log("끝", "이번에 처리", total, "음성 %.1f시간" % (audio / 3600), "남은 것", todo - total)


if __name__ == "__main__":
    main()
