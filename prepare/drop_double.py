"""문장 전체를 두 번 읽었는데 글은 한 번만 남긴 조각을 학습 목록에서 뺀다. 소리와 글이 어긋나기 때문이다.

  python prepare/drop_double.py [--write]
  meta/train_all.jsonl(빼기 전) → meta/train.jsonl, meta/dropped_double.jsonl. 검증과 시험 목록은 건드리지 않는다.
"""
import json, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core"))
from common import ROOT, read_jsonl, spoken

META = os.path.join(ROOT, "meta")
END = re.compile(r"[.?!…][\"'’”]*$")
# 규칙으로 못 찾아 직접 읽고 정한 문장들. 대본 문장이라 저장소에 두지 않는다
# {"starts": [앞 문장에 마침표가 없는데 문장 시작으로 볼 것], "whole": [거의 같은 문장을 두 번 읽은 것]}
MANUAL = f"{META}/double_manual.json"
manual = json.load(open(MANUAL, encoding="utf-8")) if os.path.exists(MANUAL) else {}
STARTS, WHOLE = manual.get("starts", []), manual.get("whole", [])


def words(text):
    tokens, out = text.split(), []
    for i, t in enumerate(tokens):
        s = spoken(t, " ".join(tokens[i + 1:i + 2]))
        if s or not out:
            out.append([t, s])
        else:
            out[-1][0] += " " + t
    return out


def doubles(text):
    """문장 처음부터 끝까지가 곧바로 한 번 더 나오는 자리의 (문장, 두 번 이어진 소리)."""
    w = words(text)
    sound = lambda i, j: "".join(s for _, s in w[i:j])
    for i in range(len(w)):
        for n in range(1, (len(w) - i) // 2 + 1):
            if not (END.search(w[i + n - 1][0]) and END.search(w[i + 2 * n - 1][0])):
                continue
            s = " ".join(t for t, _ in w[i:i + n])
            if (i == 0 or END.search(w[i - 1][0]) or s in STARTS) and sound(i, i + n) == sound(i + n, i + 2 * n):
                yield s, sound(i, i + 2 * n)


def dropped_sentence(row, before):
    now = "".join(s for _, s in words(row["text"]))
    was = "".join(s for _, s in words(before))
    for s, twice in doubles(before):
        if now.count(twice) < was.count(twice):      # 글에 두 번 다 남아 있으면 어긋나지 않는다
            return s


if __name__ == "__main__":
    changed = {r["id"]: r for r in read_jsonl(f"{META}/clean/changed.jsonl")}
    before = {k: r["text_before"] for k, r in changed.items()}
    if not os.path.exists(f"{META}/train_all.jsonl"):
        shutil.copyfile(f"{META}/train.jsonl", f"{META}/train_all.jsonl")
    keep, drop = [], []
    for r in read_jsonl(f"{META}/train_all.jsonl"):
        s = dropped_sentence(r, before.get(r["id"], r["text_verbatim"]))
        s = s or next((f["cut"] for f in changed.get(r["id"], {}).get("fixes", []) if f["cut"] in WHOLE), None)
        if s:
            drop.append(r | {"text_before": before.get(r["id"], r["text_verbatim"]), "read_twice": s})
        else:
            keep.append(r)
    print("뺌", len(drop), "남음", len(keep), round(sum(r["sec"] for r in keep) / 3600, 2), "시간")
    for r in drop:
        print(" -", r["read_twice"])
    if "--write" in sys.argv:
        for name, rows in (("train", keep), ("dropped_double", drop)):
            with open(f"{META}/{name}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
