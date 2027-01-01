"""조각을 약 250MB씩 tar로 묶는다. FLAC 바이트는 그대로 옮기고, 묶음마다 같은 순서의 목록(jsonl)을 둔다.

  python prepare/pack.py test      처음 보는 문장을 포함한 시험용 전체 → work/packed/test/
  python prepare/pack.py test2     대본 02-04의 시험용 → work/packed/test2/
  python prepare/pack.py general   공개 일반 음성을 원출처에서 받아 → work/packed/general/, 검증용 75조각은 work/general_dev/
  python prepare/pack.py dev       검증용(dev, dev2, seen, 일반 음성) → work/packed/dev/
  python prepare/pack.py own       구음장애 학습 조각을 쓰는 순서로 → work/packed/own/
dev는 general 다음에 돌린다. 만든 묶음은 다시 열어 위치, MD5, 형식, 길이를 확인한다.
"""
import collections, glob, hashlib, io, json, os, random, re, subprocess, sys, tarfile
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from common import ROOT, SR, read_jsonl, sentences

LIMIT, META, SOURCE = 250_000_000, f"{ROOT}/meta", f"{ROOT}/general_source"
HF, SLR = "https://huggingface.co/datasets", "https://openslr.elda.org/resources"
FLEURS, SVQ = "70bb2e84b9", "a23ce00122"                     # 받을 때의 개정
SHARE = dict(zeroth=0.30, svq=0.20, fleurs=0.15)             # 묶음 앞쪽에서 음성 길이의 비중


# ---- 묶기

def pack(name, pairs):
    """pairs는 (행, FLAC 바이트). 행에 tar 이름, 위치(at), 크기(size), md5를 적는다."""
    folder = f"{ROOT}/packed/{name}"
    os.makedirs(folder, exist_ok=True)
    if os.listdir(folder):
        sys.exit(f"{folder}가 비어 있지 않다")
    tar, number, part = None, -1, []

    def close():
        tar.close()
        with open(f"{folder}/{name}_{number:03d}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    for r, data in pairs:
        if tar is None or tar.offset + len(data) > LIMIT:
            if tar:
                close()
            number, part = number + 1, []
            tar = tarfile.open(f"{folder}/{name}_{number:03d}.tar", "w", format=tarfile.PAX_FORMAT)
        info = tarfile.TarInfo(r["id"] + ".flac")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        part.append(r | dict(tar=f"{name}_{number:03d}.tar", at=tar.offset - (len(data) + 511) // 512 * 512, size=len(data), md5=hashlib.md5(data).hexdigest()))
    close()
    check(name)


def check(name):
    import soundfile
    count, sec = 0, 0.0
    for path in sorted(glob.glob(f"{ROOT}/packed/{name}/*.jsonl")):
        rows = read_jsonl(path)
        with tarfile.open(path[:-6] + ".tar") as t:
            assert len(t.getnames()) == len(rows)
        with open(path[:-6] + ".tar", "rb") as f:
            for r in rows:
                f.seek(r["at"])
                data = f.read(r["size"])
                info = soundfile.info(io.BytesIO(data))
                assert hashlib.md5(data).hexdigest() == r["md5"] and info.samplerate == SR and info.channels == 1 and abs(info.duration - r["sec"]) < 0.05
                count, sec = count + 1, sec + info.duration
    print(name, count, "조각", round(sec / 3600, 2), "시간, 검사 통과", flush=True)


class Segments:
    """segment.py가 만든 묶음에서 조각의 FLAC 바이트를 꺼낸다."""

    def __init__(self):
        self.at, self.files = {}, {}

    def __call__(self, r):
        tar = r["tar"]
        if tar not in self.files:
            with tarfile.open(f"{ROOT}/segments/{tar}") as t:
                self.at.update({(tar, m.name): (m.offset_data, m.size) for m in t})
            self.files[tar] = os.open(f"{ROOT}/segments/{tar}", os.O_RDONLY)
        offset, size = self.at[tar, r["id"] + ".flac"]
        return os.pread(self.files[tar], size, offset)


# ---- 공개 일반 음성: (음성 경로, 행). hold=True면 검증용 후보로 뗀다

def grab(url, name):
    path = f"{SOURCE}/{name}"
    os.makedirs(SOURCE, exist_ok=True)
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSfL", "--retry", "8", "-C", "-", "-o", path + ".part", url], check=True)
        os.replace(path + ".part", path)
    return path


def unpack(url, name):
    folder = f"{SOURCE}/{name}"
    if not os.path.exists(f"{folder}/OK"):
        os.makedirs(folder, exist_ok=True)
        with tarfile.open(grab(url, name + ".tar.gz")) as t:
            t.extractall(folder, filter="data")
        open(f"{folder}/OK", "w").close()
    return folder


def tidy(text):
    return re.sub(r"\s+", " ", text).strip()


def row(source, name, who, text, hold):
    return dict(id=f"{source}_{name}", set=source, speaker=f"{source}-{who}", grade="0", kind="일반", text=text, text_verbatim=text, hold=hold)


def zeroth():
    folder, text = unpack(f"{SLR}/40/zeroth_korean.tar.gz", "zeroth"), {}
    for path in glob.glob(folder + "/**/*.trans.txt", recursive=True):
        with open(path, encoding="utf-8") as f:
            for line in f:
                k, _, t = line.strip().partition(" ")
                text[k] = tidy(t)
    for path in sorted(glob.glob(folder + "/**/*.flac", recursive=True)):
        k = os.path.basename(path)[:-5]
        if k in text:                                        # 원문에 문장부호가 없다. 평서문 끝에만 마침표를 붙인다
            yield path, row("zeroth", k, k.split("_")[0], text[k] + ("." if text[k].endswith("다") else ""), "test_data" in path)


def fleurs():
    for split in ("train", "dev"):                           # test는 공개 시험용이라 쓰지 않는다
        base = f"{HF}/google/fleurs/resolve/{FLEURS}/data/ko_kr"
        at = {os.path.basename(p): p for p in glob.glob(unpack(f"{base}/audio/{split}.tar.gz", f"fleurs_{split}") + "/**/*.wav", recursive=True)}
        with open(grab(f"{base}/{split}.tsv", f"fleurs_{split}.tsv"), encoding="utf-8") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                if c[1] in at:                               # 화자 번호가 없어 파일마다 다른 화자로 두고 이어 붙이지 않는다
                    yield at[c[1]], row("fleurs", f"{split}_{c[1][:-4]}", c[1][:-4], tidy(c[2]), split == "dev")


def svq():
    import pyarrow.parquet as pq
    base, folder = f"{HF}/google/mseb_svq/resolve/{SVQ}/1.0.0", f"{SOURCE}/svq"
    os.makedirs(folder, exist_ok=True)
    info = {r["utt_id"]: r for r in read_jsonl(grab(f"{base}/speech_transcription.jsonl", "svq.jsonl")) if r["locale"] == "ko_kr"}
    for place in ("clean", "traffic_noise"):                 # 다른 사람 말소리가 섞이는 두 환경은 뺀다
        for batch in pq.ParquetFile(grab(f"{base}/audio/utts_ko_kr_{place}.parquet", f"svq_{place}.parquet")).iter_batches(200):
            for r in batch.to_pylist():
                k, wave = r["utt_id"], r.get("waveform") or r.get("audio")
                if k in info:
                    with open(f"{folder}/{k}.wav", "wb") as f:
                        f.write(wave["bytes"] if isinstance(wave, dict) else wave)
                    yield f"{folder}/{k}.wav", row("svq", k, info[k]["speaker_id"][-8:], tidy(info[k]["transcript_truth"]), False)


def to_flac(item):
    import numpy as np, soundfile
    path, r = item
    wave, rate = soundfile.read(path, dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(1)
    if rate != SR:
        import librosa
        wave = librosa.resample(wave, orig_sr=rate, target_sr=SR, res_type="soxr_hq")
    out = io.BytesIO()
    soundfile.write(out, np.clip(wave, -1, 1 - 1 / 32768), SR, format="FLAC", subtype="PCM_16")
    return r | dict(sec=round(len(wave) / SR, 3)), out.getvalue()


def general():
    """시험·검증 문장과 겹치는 것을 빼고, 같은 글의 두 번째 녹음은 첫 번째들이 다 나온 뒤에 둔다."""
    ours = {s for name in ("test", "valid", "dev", "train") for r in read_jsonl(f"{META}/{name}.jsonl") if name != "train" or r["script"] == "02-04"
            for s in sentences(r["text"]) + sentences(r["text_verbatim"])}
    pattern = re.compile("|".join(map(re.escape, sorted((s for s in ours if len(s) >= 6), key=len, reverse=True))) or r"(?!)")
    plain = lambda r: "".join(sentences(r["text"]))
    got, held = collections.defaultdict(list), collections.defaultdict(list)
    with ProcessPoolExecutor() as pool:
        for source in (svq, fleurs, zeroth):
            for r, data in pool.map(to_flac, source(), chunksize=16):
                text = plain(r)
                if text and 1 <= r["sec"] <= 28 and len(text) / r["sec"] <= 12 and not set(sentences(r["text"])) & ours and not pattern.search(text):
                    (held if r.pop("hold") else got)[r["set"]].append((r, data))
    rng, side = random.Random(7), []
    names = sorted({plain(r) for r, _ in got["svq"]})         # svq는 따로 나뉜 것이 없어 문장 25개를 통째로 뗀다
    rng.shuffle(names)
    held["svq"] = [x for x in got["svq"] if plain(x[0]) in set(names[:25])]
    for k in sorted(held):
        pool, used = sorted(held[k], key=lambda x: x[0]["id"]), set()
        rng.shuffle(pool)
        for r, data in pool:
            if plain(r) not in used and len(used) < 25 and r["sec"] <= 20:
                used.add(plain(r))
                side.append((r | dict(part="general"), data))
    taken = {s for r, _ in side for s in sentences(r["text"])}
    for k in got:
        items, count, turn = sorted((x for x in got[k] if not set(sentences(x[0]["text"])) & taken), key=lambda x: x[0]["id"]), collections.Counter(), []
        rng.shuffle(items)
        for r, _ in items:
            turn.append(count[plain(r)])
            count[plain(r)] += 1
        got[k] = [items[i] for i in sorted(range(len(items)), key=lambda i: (turn[i], i))]
    order, sec, at = [], collections.Counter(), collections.Counter()
    while live := [k for k in got if at[k] < len(got[k])]:
        k = min(live, key=lambda k: (sec[k] / SHARE[k], k))
        item = got[k][at[k]]
        at[k] += 1
        sec[k] += item[0]["sec"]
        order.append(item)
    pack("general", order)
    os.makedirs(f"{ROOT}/general_dev", exist_ok=True)
    for r, data in side:
        with open(f"{ROOT}/general_dev/{r['id']}.flac", "wb") as f:
            f.write(data)
    with open(f"{ROOT}/general_dev/list.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r, _ in side)


# ---- 구음장애 음성

def dev():
    get, test = Segments(), {r["text"] for r in read_jsonl(f"{META}/test.jsonl") if r["sentence"] == "unseen"}
    pairs = [(r | dict(part=part) | (dict(in_test=r["text"] in test) if part == "dev" else {}), get(r))
             for part in ("dev", "dev2", "seen") for r in read_jsonl(f"{META}/{part}.jsonl")]
    for r in read_jsonl(f"{ROOT}/general_dev/list.jsonl"):
        with open(f"{ROOT}/general_dev/{r['id']}.flac", "rb") as f:
            pairs.append((r, f.read()))
    pack("dev", pairs)


def own_order(rows, epochs=5, cap=2):
    """에폭마다 새로 쓸 조각을 앞에서부터 차례로 놓는다. 등급이 원래 비율에 가깝도록 번갈아 고른다."""
    said, base = [sentences(r["text"]) for r in rows], collections.Counter(r["grade"] for r in rows)
    used, order, rng = [False] * len(rows), [], random.Random(7)
    for _ in range(epochs):
        line, n, count = [], collections.Counter(), collections.Counter()
        by = {g: [i for i in range(len(rows)) if not used[i] and rows[i]["grade"] == g] for g in base}
        for v in by.values():
            rng.shuffle(v)
            v.reverse()
        while live := [g for g in by if by[g]]:
            i = by[min(live, key=lambda g: (count[g] / base[g], g))].pop()
            c = collections.Counter(said[i])
            if c and all(n[x] + k <= cap for x, k in c.items()):
                n.update(c)
                line.append(i)
                count[rows[i]["grade"]] += 1
        rng.shuffle(line)
        for i in line:
            used[i] = True
        order += line
    rest = [i for i in range(len(rows)) if not used[i]]
    return order + rng.sample(rest, len(rest))


def own():
    rows, get, keep = read_jsonl(f"{META}/train.jsonl"), Segments(), {r["id"] for r in read_jsonl(f"{META}/own_train.jsonl")}
    random.Random(7).shuffle(rows)
    rows = [r for r in rows if r["id"] in keep]
    pack("own", ((rows[i], get(rows[i])) for i in own_order(rows)))


def plain_list(name):
    get = Segments()
    pack(name, ((r, get(r)) for r in read_jsonl(f"{META}/{name}.jsonl")))


if __name__ == "__main__":
    jobs = dict(test=lambda: plain_list("test"), test2=lambda: plain_list("test2"), general=general, dev=dev, own=own)
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
