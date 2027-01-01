"""조각 글에서 더듬어 반복하거나 고쳐 말한 부분을 지운다. 같은 문장을 읽은 다른 화자의 글을 근거로 쓴다.

  python prepare/clean_text.py   → meta/clean/seg_*.jsonl (학습에 쓸 조각), changed.jsonl, unsure.jsonl
  clean: same(그대로), fixed(고침, 원래 글은 text_before), unsure(판단 못 함, 학습에서 뺌)
"""
import collections, functools, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core"))
from common import ROOT, load_labels, parse_words, read_jsonl, speaker_groups, spoken, syllable_distance

BASE = ROOT
OUT = f"{BASE}/meta/clean"
MAX_WORDS = 12       # 한 번에 지울 수 있는 어절 수
MIN_SUPPORT = 3      # 고친 글을 그대로 읽은 다른 화자 묶음 수
NUMBER = set("영공일이삼사오육륙칠팔구십백천만억")

rows = load_labels(BASE)
group_of = speaker_groups(rows)
COUNT = set("한 두 세 네 다섯 여섯 일곱 여덟 아홉 열 스물 서른 마흔 쉰 예순".split())
FINAL = re.compile(r"(줘|어요|아요|해요|세요|예요|에요|니다|니까)$")
corpus, lexicon = collections.defaultdict(str), collections.Counter()
for r in rows:
    corpus[group_of[r["speaker"]]] += "|" + "".join(w["spoken"] for w in parse_words(r["text"]) if w["keep"])
    lexicon.update({w["spoken"] for w in parse_words(r["text"]) if w["keep"] and not w["frag"]})


@functools.lru_cache(None)
def readers(s):
    return frozenset(g for g, t in corpus.items() if s in t)


def support(s, me):
    return len(readers(s) - {me})


def words_of(text):
    """[(표기, 소리)]. 소리가 없는 기호는 앞 어절에 붙인다."""
    tokens, out = text.split(), []
    for i, t in enumerate(tokens):
        s = spoken(t, " ".join(tokens[i + 1:i + 2]))
        if s or not out:
            out.append((t, s))
        else:
            out[-1] = (out[-1][0] + " " + t, out[-1][1])
    return out


def sound(ws):
    return "".join(s for _, s in ws)


def alike(cut, rest):
    """지울 토막이 바로 뒤(rest)를 다시 말한 것처럼 보이는가."""
    if not cut or not rest:
        return False
    if rest.startswith(cut):
        return True
    n = min(len(cut), len(rest))
    near = sum(syllable_distance(a, b) <= 1.0 for a, b in zip(cut, rest))
    if len(cut) == 1:
        return near == 1
    return near >= 1 and syllable_distance(cut[0], rest[0]) <= 1.0 and near / len(cut) >= 0.5 and n == len(cut)


def context(ws, i, step, size):
    """i에서 step 방향으로 size 글자를 넘길 때까지 모은다."""
    s = ""
    while 0 <= i < len(ws) and len(s) < size:
        s = s + ws[i][1] if step > 0 else ws[i][1] + s
        i += step
    return s


def judge(ws, i, j, me):
    """ws[i:j]를 지웠을 때의 (고친 글 근거, 원래 글 근거, 문맥 길이)."""
    best = (0, 0, 0)
    for size in (8, 5, 3):
        left, right = context(ws, i - 1, -1, size), context(ws, j, 1, size + 2)
        joined = left + right
        if len(joined) < 6 or not right:
            continue
        a = support(joined, me)
        if a >= MIN_SUPPORT:
            # 원래 글은 좁은 문맥으로 봐서 정상 반복을 넓게 살린다
            narrow = context(ws, i - 1, -1, 1) + sound(ws[i:j]) + context(ws, j, 1, 2)
            b = max(support(left + sound(ws[i:j]) + right, me), support(narrow, me))
            return a, b, len(joined)
    return best


def numeric(ws):
    s = sound(ws)
    return bool(s) and set(s) <= NUMBER


def ended(token):
    return bool(re.search(r"[.?!…][\"'’”]*$", token))


def verdict(ws, i, j, free):
    """ws[i:j]를 지워도 되는 모양인가: fix, unsure, None(건드리지 않음)."""
    cut, s = ws[i:j], sound(ws[i:j])
    rest = context(ws, j, 1, len(s) + 1)
    if numeric(cut) or not alike(s, rest):
        return None
    tokens = [t for t, _ in cut]
    if rest.startswith(s):
        k, n = j, 0                                   # 물음과 대답처럼 끝 부호만 다른 문장 쌍은 정상이다
        while n < len(s):
            n += len(ws[k][1])
            k += 1
        if ended(tokens[-1]) and n == len(s) and ended(ws[k - 1][0]) and tokens[-1][-1] != ws[k - 1][0][-1]:
            return None
        return "fix"
    if ended(tokens[-1]):
        return None                                   # 끝까지 말한 다른 문장
    if free or any(ended(t) for t in tokens) or any(FINAL.search(x) for _, x in cut):
        return "unsure"
    if any(x in COUNT or numeric([(t, x)]) or re.search(r"\d", t) for t, x in cut):
        head = context(ws, j, 1, len(s))              # 숫자를 바꿔 말한 것은 어느 쪽이 맞는지 모른다
        if any((x in COUNT or numeric([(t, x)]) or re.search(r"\d", t)) and x not in head for t, x in cut):
            return "unsure"
    same = sum(x == y for x, y in zip(s, rest)) / len(s)
    if same < 0.6 and len(cut) == 1 and lexicon[s] >= 5:
        return "unsure"                               # 첫소리만 비슷한 멀쩡한 낱말
    return "fix"


def mixed(ws, i, j, me):
    """지울 토막의 뒷부분이 원래 문장에 있던 말이면 참."""
    left, right = context(ws, i - 1, -1, 3), context(ws, j, 1, 5)
    if any(support(left + sound(ws[k:j]) + right, me) >= MIN_SUPPORT for k in range(i + 1, j)):
        return True
    # 앞말에 이어지는 다른 문장이 따로 있으면 고쳐 말한 것이 아니다
    after = left + context(ws, j, 1, 40)
    heads = [left + sound(ws[i:k]) for k in range(i + 2, j + 1)] if left else []
    return any(len(h) >= 6 and not after.startswith(h) and support(h, me) >= MIN_SUPPORT for h in heads)


def looped(ws, i, j, me):
    """한 녹음에서 같은 문장을 되풀이해 튼 것. 두 번 다 온전한 소리라 고치면 안 된다."""
    return len(sound(ws[i:j])) >= 6 and corpus[me].count(sound(ws[i:j])) >= 8


def find_fix(ws, me, free):
    best, doubt = None, None
    for i in range(len(ws)):
        for j in range(i + 1, min(len(ws), i + MAX_WORDS) + 1):
            v = verdict(ws, i, j, free)
            if not v:
                continue
            a, b, n = judge(ws, i, j, me)
            if a >= MIN_SUPPORT and b * 10 <= a and b <= 2:
                if v == "unsure" or mixed(ws, i, j, me) or looped(ws, i, j, me):
                    doubt = doubt or (i, j)
                    continue
                key = (n, a, -(j - i))
                if best is None or key > best[0]:
                    best = key, i, j, a, b
    return best, doubt


def leftover(ws, me):
    """고치지 못했지만 더듬은 것처럼 보이는 반복. 다른 화자도 그렇게 읽었으면 정상이다."""
    for i in range(len(ws)):
        t, s = ws[i]
        if re.match(r"(..+)\1", s) and not numeric([ws[i]]) and support(s, me) == 0:
            return i, i + 1
        for j in range(i + 1, min(len(ws), i + MAX_WORDS) + 1):
            cut = sound(ws[i:j])
            rest = context(ws, j, 1, len(cut))
            exact = rest.startswith(cut)
            near = j - i <= 3 and len(cut) >= 3 and rest[:2] == cut[:2] and not any(ended(t) for t, _ in ws[i:j])
            if not cut or not (exact or near) or numeric(ws[i:j]) or not verdict(ws, i, j, False):
                continue
            if support(cut + rest, me) >= 1 and (near or support(context(ws, i - 1, -1, 1) + cut + rest, me) >= 1):
                continue
            return i, j
    return None


def clean(text, me, free):
    ws, notes = words_of(text), []
    while len(notes) < 8:
        hit, doubt = find_fix(ws, me, free)
        if not hit:
            break
        _, i, j, a, b = hit
        notes.append(dict(cut=" ".join(t for t, _ in ws[i:j]), readers=a, before=b))
        ws = ws[:i] + ws[j:]
    return ws, notes, doubt or leftover(ws, me)


def save(name, items):
    with open(f"{OUT}/{name}", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in items)


def main():
    os.makedirs(OUT, exist_ok=True)
    count, changed, unsure = collections.Counter(), [], []
    for f in sorted(glob.glob(f"{BASE}/segments/seg_*.jsonl")):
        keep = []
        for m in read_jsonl(f):
            if m["quality"] != "ok":
                continue
            if not m["spoken"].strip() or not m["text"].strip():
                count["empty"] += 1
                continue
            ws, notes, odd = clean(m["text"], group_of[m["speaker"]], m["script"] == "03")   # 03은 저마다 다른 말을 한다
            m["clean"] = "unsure" if odd else "fixed" if notes else "same"
            if notes and not odd:
                m["text_before"], m["fixes"] = m["text"], notes
                m["text"] = " ".join(t for t, _ in ws)
                m["spoken"] = " ".join(s for _, s in ws if s)
            count[m["clean"]] += 1
            if odd:
                m["odd"] = " ".join(t for t, _ in ws[odd[0]:odd[1]])
                unsure.append(m)
            else:
                keep.append(m)
                changed += [m] if notes else []
        name = os.path.basename(f)
        save(name, keep)
    for path, items in (("changed.jsonl", changed), ("unsure.jsonl", unsure)):
        save(path, items)
    print(dict(count))


if __name__ == "__main__":
    main()
