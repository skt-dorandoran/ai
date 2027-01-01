"""설정별 CER, WER과 기준에서 바뀐 양의 화자 단위 부트스트랩 95% 구간. 집계만 work/results/<이름>.json에 적는다.

  python evaluate/compare.py unseen 원래=work/results/test_unseen_e0000_d0000_beam5.jsonl 새모델=work/results/test_unseen_e0875_d0125_beam5.jsonl
  첫 번째가 기준이다.
"""
import collections, json, os, random, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{os.path.dirname(HERE)}/core")
from common import ROOT, read_jsonl
from score import errors

tag, runs = sys.argv[1], [x.split("=", 1) for x in sys.argv[2:]]
data = {n: {r["id"]: r for r in read_jsonl(p)} for n, p in runs}
names = [n for n, _ in runs]
rows = data[names[0]]
assert all(rows.keys() == data[n].keys() for n in names) and all(data[n][i]["text"] == r["text"] for n in names for i, r in rows.items())
best = lambda r: min((errors(r["text"], r["heard"]), errors(r["text_verbatim"], r["heard"])), key=lambda e: e[0] / max(1, e[1]))
score = {n: {i: best(data[n][i]) for i in rows} for n in names}
groups = {"전체": list(rows)}
for g in "123":
    groups[f"등급 {g}"] = [i for i, r in rows.items() if r["grade"] == g]
groups = {k: v for k, v in groups.items() if v}
rate = lambda s, j: 100 * s[j] / s[j + 1]


def interval(ids, a, b, times=5000):
    by = collections.defaultdict(lambda: [0] * 8)
    for i in ids:
        for j, v in enumerate((*score[a][i], *score[b][i])):
            by[rows[i]["speaker"]][j] += v
    people, rng, out = list(by.values()), random.Random(7), []
    diff = lambda s: (rate(s, 4) - rate(s, 0), rate(s, 6) - rate(s, 2))
    for _ in range(times):
        out.append(diff([sum(c) for c in zip(*rng.choices(people, k=len(people)))]))
    d = diff([sum(c) for c in zip(*people)])
    cut = lambda k: [round(sorted(x[k] for x in out)[i], 2) for i in (int(times * .025), int(times * .975) - 1)]
    return dict(cer=round(d[0], 2), cer_95=cut(0), wer=round(d[1], 2), wer_95=cut(1))


result = {}
for k, ids in groups.items():
    result[k] = dict(pieces=len(ids), speakers=len({rows[i]["speaker"] for i in ids}), runs={})
    print(k, len(ids), "조각", result[k]["speakers"], "명")
    for n in names:
        s = [sum(c) for c in zip(*(score[n][i] for i in ids))]
        v = dict(cer=round(rate(s, 0), 2), wer=round(rate(s, 2), 2), capped=sum(bool(data[n][i]["capped"]) for i in ids))
        if n != names[0]:
            v["change"] = interval(ids, names[0], n)
        result[k]["runs"][n] = v
        print("  ", n, v["cer"], v["wer"], v["capped"], v.get("change", ""))
with open(f"{ROOT}/results/{tag}.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
