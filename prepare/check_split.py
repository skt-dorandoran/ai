"""시험 조각에 학습에서 본 문장인지 표시하고, 분할을 검사해 요약을 찍는다.

  sentence: seen(글의 80% 이상이 학습에 있음), partial, unseen(20% 미만)
"""
import collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core"))
from common import ROOT, load_labels, read_jsonl, speaker_groups

BASE = ROOT
N = 8                                     # 이 글자 수만큼 이어서 같으면 본 글로 친다


def grams(m):
    s = m["spoken"].replace(" ", "")
    return [s[i:i + N] for i in range(max(1, len(s) - N + 1))]


parts = {p: read_jsonl(f"{BASE}/meta/{p}.jsonl") for p in ("train", "valid", "test")}
known = {g for m in parts["train"] for g in grams(m)}
whole = "|".join(m["spoken"].replace(" ", "") for m in parts["train"])
for m in parts["test"]:
    g = grams(m)
    short = len(m["spoken"].replace(" ", "")) < N
    share = float(g[0] in whole) if short else sum(x in known for x in g) / len(g)
    m["seen_share"] = round(share, 3)
    m["sentence"] = "seen" if share >= 0.8 else "unseen" if share < 0.2 else "partial"
with open(f"{BASE}/meta/test.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in parts["test"])

groups = speaker_groups(load_labels(BASE))
everything = [m for items in parts.values() for m in items]
where = collections.defaultdict(set)
for p, items in parts.items():
    for m in items:
        where[groups[m["speaker"]]].add(p)
checks = {
    "id 중복": len(everything) - len({m["id"] for m in everything}),
    "화자 묶음 겹침": sum(len(v) > 1 for v in where.values()),
    "학습·검증의 대본 04": sum(m["script"].split("-")[0] == "04" for p in ("train", "valid") for m in parts[p]),
    "빈 글": sum(not m["text"].strip() or not m["spoken"].strip() for m in everything),
    "30초 초과": sum(m["sec"] > 30 for m in everything),
    "ok 아닌 조각": sum(m["quality"] != "ok" for m in everything),
    "unsure 조각": sum(m["clean"] == "unsure" for m in everything),
}
for p, items in parts.items():
    print(p, "조각", len(items), "%.2f시간" % (sum(m["sec"] for m in items) / 3600), "화자", len({m["speaker"] for m in items}),
          "묶음", len({groups[m["speaker"]] for m in items}), "고침", sum(m["clean"] == "fixed" for m in items))
    for g in "123":
        some = [m for m in items if m["grade"] == g]
        print("  등급", g, len(some), "%.2f시간" % (sum(m["sec"] for m in some) / 3600), "화자", len({m["speaker"] for m in some}))
    print("  종류", dict(collections.Counter(m["kind"] for m in items)))
print("시험 문장", dict(collections.Counter(m["sentence"] for m in parts["test"])),
      "| 대본 04", dict(collections.Counter(m["sentence"] for m in parts["test"] if m["script"].split("-")[0] == "04")),
      "| unseen_script", sum(m["unseen_script"] for m in parts["test"]))
print(checks)
sys.exit(any(checks.values()))
