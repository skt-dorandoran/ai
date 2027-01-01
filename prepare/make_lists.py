"""학습, 검증, 시험에 쓸 최종 목록을 만든다. 같은 입력이면 늘 같은 결과가 나온다.

  python prepare/make_lists.py     → work/meta/{own_train,dev,dev2,test2,seen}.jsonl
  own_train  학습. 대본 04와 02-04, 그리고 그 대본의 문장이 섞인 조각을 모두 뺀다
  dev        대본 04를 시험 화자가 아닌 사람이 읽은 것
  dev2       대본 02-04를 학습 화자가 읽은 것
  test2      대본 02-04를 시험 화자가 읽은 것
  seen       학습에 나온 문장을 학습에 없는 화자가 읽은 것. 외운 정도를 본다
실험에 쓴 dev(471조각)를 뽑은 코드는 남아 있지 않다. 여기의 pick_dev는 등급별 수를 맞춰 새로 뽑으므로 같은 조각이 나오지 않는다.
"""
import collections, glob, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "core"), HERE]
from common import ROOT, read_jsonl, sentences
from split import held_out, kind

HELD, META, Counter = "02-04", f"{ROOT}/meta", collections.Counter
said = lambda r: sentences(r["text"]) + sentences(r["text_verbatim"])


def pick_dev(count={"1": 184, "2": 196, "3": 91}):
    with open(f"{META}/split.json", encoding="utf-8") as f:
        part = json.load(f)["speakers"]
    pool = []
    for path in sorted(glob.glob(f"{META}/clean/seg_*.jsonl")):
        for r in read_jsonl(path):
            if held_out(r["script"]) and part[r["speaker"]] != "test" and 3 <= r["sec"] <= 20:
                pool.append(r | dict(tar=os.path.basename(path)[:-6] + ".tar", kind=kind(r)))
    return spread(pool, count)


def spread(pool, count):
    """등급마다 정한 수만큼, 덜 나온 글과 덜 나온 화자부터 번갈아 고른다."""
    random.Random(7).shuffle(pool)
    out, texts, people, left = [], Counter(), Counter(), dict(count)
    by = {g: [r for r in pool if r["grade"] == g] for g in count}
    while any(left[g] and by[g] for g in count):
        for g in sorted(count):
            if left[g] and by[g]:
                r = min(by[g], key=lambda r: (max((texts[s] for s in said(r)), default=0), people[r["speaker"]], sum(texts[s] for s in said(r))))
                by[g].remove(r)
                out.append(r)
                left[g] -= 1
                texts.update(set(said(r)))
                people[r["speaker"]] += 1
    return out


def main():
    lists = {s: read_jsonl(f"{META}/{s}.jsonl") for s in ("train", "valid", "test")}
    path = f"{META}/dev.jsonl"
    dev = read_jsonl(path) if os.path.exists(path) else pick_dev()
    unseen = [r for r in lists["test"] if r["sentence"] == "unseen"]
    ban = {s for r in dev + unseen + [r for x in lists.values() for r in x if r["script"] == HELD] for s in said(r)}
    long = sorted((s for s in ban if len(s) >= 6), key=len, reverse=True)
    pattern = re.compile("|".join(map(re.escape, long)) or r"(?!)")
    hit = lambda r: bool(set(said(r)) & ban or pattern.search("".join(sentences(r["text"]))))

    train = [r for r in lists["train"] if r["script"] != HELD and not hit(r)]
    dev2 = spread([r for r in lists["train"] if r["script"] == HELD], {"1": 100, "2": 100, "3": 100})
    test2 = [r for r in lists["test"] if r["script"] == HELD]
    known = {s for r in train for s in sentences(r["text"])}
    rest = [r for r in lists["valid"] if r["script"] != HELD and sentences(r["text"]) and set(sentences(r["text"])) <= known]
    random.Random(7).shuffle(rest)
    seen = []
    for g in "123":
        by, some = collections.defaultdict(list), []
        for r in rest:
            if r["grade"] == g:
                by[r["speaker"]].append(r)
        while len(some) < 20 and any(by.values()):
            some += [by[w].pop() for w in sorted(by) if by[w]]
        seen += some[:20]
    for name, rows in dict(own_train=train, dev=dev, dev2=dev2, test2=test2, seen=seen).items():
        with open(f"{META}/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(name, len(rows), "조각", round(sum(r["sec"] for r in rows) / 3600, 2), "시간, 화자", len({r["speaker"] for r in rows}))
    both = known & {s for r in dev + dev2 + test2 for s in sentences(r["text"])}
    print("학습과 겹치는 dev, dev2, test2 문장", len(both))
    sys.exit(bool(both))


if __name__ == "__main__":
    main()
