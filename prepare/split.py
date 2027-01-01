"""화자 묶음 기준으로 학습/검증/시험을 나누고, 대본이 얼마나 겹치는지 센다. 조각 목록은 clean_text.py를 먼저 돌려 만든다.

  python prepare/split.py            화자 배정과 대본 겹침 분석 → meta/split.json
  조각이 있으면 조각 단위 목록도 만든다 → meta/{train,valid,test}.jsonl
"""
import argparse, collections, glob, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from common import ROOT, load_labels, read_jsonl, sentences, speaker_groups

HOLDOUT = "04"                            # 시험 화자가 읽은 이 대본(04, 04-2000 등)은 '처음 보는 문장' 시험에 쓰고 학습에서는 뺀다
KIND = {"21": "조음", "24": "발성", "27": "전음성", "28": "감음신경성", "32": "감음신경성"}


def kind(row):
    return KIND[row["dir"][:2]]


def held_out(script):
    return script.split("-")[0] == HOLDOUT


def shingles(text, n=12):
    return {text[i:i + n] for i in range(0, max(1, len(text) - n + 1), 3)}


def assign(rows, groups, seed=7):
    """장애 종류, 등급별 글자 수가 목표 비율(시험 12%, 검증 5%)에 가깝도록 화자 묶음을 고른다."""
    amount = collections.defaultdict(collections.Counter)
    for r in rows:
        amount[groups[r["speaker"]]][kind(r), r["grade"]] += len(r["text"])
    total = sum(amount.values(), collections.Counter())
    result, free = {}, sorted(amount)
    for part, share in (("test", 0.12), ("valid", 0.05)):
        best = None
        for trial in range(4000):
            rng = random.Random(seed * 100000 + trial)
            pick = rng.sample(free, min(len(free), round(len(amount) * share)))
            got = sum((amount[g] for g in pick), collections.Counter())
            error = sum(abs(got[k] / total[k] - share) * (total[k] ** 0.5) for k in total)
            if best is None or error < best[0]:
                best = error, pick
        result.update({g: part for g in best[1]})
        free = [g for g in free if g not in result]
    result.update({g: "train" for g in free})
    return {speaker: result[g] for speaker, g in groups.items()}


def overlap(rows, part):
    """시험 문장이 학습에도 그대로 나오는 비율을 대본별로 센다."""
    train_sentences, by_script = set(), collections.defaultdict(lambda: [0, 0, 0])
    cache = {r["key"]: sentences(r["text"]) for r in rows}
    train_shingles = {held: set() for held in (False, True)}
    for r in rows:
        if part[r["speaker"]] == "train":
            train_sentences.update(cache[r["key"]])
            for s in cache[r["key"]]:
                train_shingles[False] |= shingles(s)
                if not held_out(r["script"]):
                    train_shingles[True] |= shingles(s)
    for r in rows:
        if part[r["speaker"]] == "test":
            for s in cache[r["key"]]:
                c = by_script[r["script"]]
                c[0] += 1
                c[1] += s in train_sentences
                known = shingles(s)
                c[2] += len(known & train_shingles[held_out(r["script"])]) * 2 >= len(known)
    return {k: dict(sentences=a, same_in_train=b, half_seen_after_holdout=c) for k, (a, b, c) in sorted(by_script.items())}, train_shingles[True]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--segments", default=f"{ROOT}/meta/clean")
    a = p.parse_args()
    rows = load_labels()
    groups = speaker_groups(rows)
    part = assign(rows, groups)
    print("화자", len(groups), "묶음", len(set(groups.values())), collections.Counter(part.values()))
    for name in ("train", "valid", "test"):
        some = [r for r in rows if part[r["speaker"]] == name]
        print(name, "파일", len(some), "글자", sum(len(r["text"]) for r in some),
              "등급", dict(sorted(collections.Counter(r["grade"] for r in some).items())),
              "종류", dict(collections.Counter(kind(r) for r in some)))
    seen, train_text = overlap(rows, part)
    print("시험 문장이 학습에도 있는지 (대본: 문장 수, 똑같은 문장, 보류 대본을 뺀 뒤 절반 이상 겹치는 문장)")
    for k, v in seen.items():
        print(" ", k, *v.values())
    held = [r for r in rows if held_out(r["script"])]
    print("보류 대본", HOLDOUT, "시험", sum(part[r["speaker"]] == "test" for r in held), "학습에서 빠지는 파일",
          sum(part[r["speaker"]] != "test" for r in held))
    os.makedirs(f"{ROOT}/meta", exist_ok=True)
    json.dump(dict(speakers=part, holdout=HOLDOUT, overlap=seen), open(f"{ROOT}/meta/split.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    lists = [f for f in sorted(glob.glob(f"{a.segments}/seg_*.jsonl")) if os.path.exists(f"{ROOT}/segments/{os.path.basename(f)[:-6]}.files.json")]
    if not lists:
        return
    parts, dropped = collections.defaultdict(list), 0
    for f in lists:
        for m in read_jsonl(f):
            name = part[m["speaker"]]
            m["tar"] = os.path.basename(f)[:-6] + ".tar"
            m["kind"] = kind(m)
            if held_out(m["script"]) and name != "test":
                dropped += 1
                continue
            known = shingles(m["spoken"].replace(" ", ""))
            m["unseen_script"] = held_out(m["script"]) and len(known & train_text) * 5 < len(known)
            parts[name].append(m)
    print("보류 대본이라 뺀 학습/검증 조각", dropped)
    for name, items in parts.items():
        with open(f"{ROOT}/meta/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in items)
        ok = [m for m in items if m["quality"] == "ok"]
        print(name, "조각", len(items), "좋음", len(ok), "%.1f시간" % (sum(m["sec"] for m in ok) / 3600))


if __name__ == "__main__":
    main()
