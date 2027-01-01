"""packed/의 묶음에서 조각을 읽고, 같은 화자의 조각을 이어 붙이는 계획을 세운다."""
import glob, io, os, random, threading

import numpy as np

from common import ROOT, SR, read_jsonl, sentences


def load_rows(split, root=None):
    rows = []
    for f in sorted(glob.glob(f"{root or ROOT}/packed/{split}/{split}_*.jsonl")):
        rows += read_jsonl(f)
    return rows


class Sounds:
    """묶음을 풀지 않고 목록의 위치(at, size)로 바로 읽는다."""

    def __init__(self, split, root=None):
        self.dir, self.files, self.lock = f"{root or ROOT}/packed/{split}", {}, threading.Lock()

    def has(self, row):
        p = f"{self.dir}/{row['tar']}"
        return os.path.exists(p) and os.path.getsize(p) >= row["at"] + row["size"]

    def __call__(self, row):
        import soundfile
        with self.lock:
            if (os.getpid(), row["tar"]) not in self.files:
                self.files[os.getpid(), row["tar"]] = os.open(f"{self.dir}/{row['tar']}", os.O_RDONLY)
        data = os.pread(self.files[os.getpid(), row["tar"]], row["size"], row["at"])
        wave, rate = soundfile.read(io.BytesIO(data), dtype="float32")
        assert rate == SR and wave.ndim == 1
        return wave


def plan_epoch(rows, tokens, seed, epoch, alone=0.3, max_sec=28.0, max_tokens=440, gap=(0.2, 0.5)):
    """한 에폭의 예시 [(조각 번호들, 사이 무음 길이들)]. seed와 epoch가 같으면 늘 같은 계획이 나온다.

    화자마다 alone 비율만큼은 한 조각 그대로 두고, 나머지는 자리가 남은 예시에 차례로 채운다."""
    rng, speakers, items = random.Random(f"{seed}-{epoch}"), {}, []
    for i, r in enumerate(rows):
        speakers.setdefault(r["speaker"], []).append(i)
    for who in sorted(speakers):
        mine = speakers[who]
        rng.shuffle(mine)
        n = round(len(mine) * alone)
        items += [([i], []) for i in mine[:n]]
        open_items = []                                # [남은 초, 남은 토큰, 번호들, 무음들]
        for i in mine[n:]:
            sec, tok, pause = rows[i]["sec"], tokens[i] + 1, round(rng.uniform(*gap), 2)
            for o in open_items:
                if o[0] >= sec + pause and o[1] >= tok:
                    o[0] -= sec + pause
                    o[1] -= tok
                    o[2].append(i)
                    o[3].append(pause)
                    break
            else:
                open_items.append([max_sec - sec, max_tokens - tok, [i], []])
        items += [(o[2], o[3]) for o in open_items]
    rng.shuffle(items)
    return items


def join(waves, gaps):
    out = [waves[0]]
    for g, w in zip(gaps, waves[1:]):
        out += [np.zeros(round(g * SR), dtype=np.float32), w]
    return np.concatenate(out)


# ---- 문장 횟수 상한과 일반 음성 섞기

def pick_capped(sents, cap, used, who=None, who_cap=0):
    """덜 쓴 것부터, 같으면 묶음 순서대로 고른다. 어떤 문장도 cap번을, 어떤 화자도 who_cap조각을 넘지 않는다. 고른 것은 used에 더한다."""
    n, w, out = {}, {}, []
    for i in sorted(range(len(sents)), key=lambda i: (used[i], i)):
        if who_cap and w.get(who[i], 0) >= who_cap:
            continue
        need = {}
        for x in sents[i]:
            need[x] = need.get(x, 0) + 1
        if need and all(n.get(x, 0) + k <= cap for x, k in need.items()):
            for x, k in need.items():
                n[x] = n.get(x, 0) + k
            if who_cap:
                w[who[i]] = w.get(who[i], 0) + 1
            out.append(i)
    for i in out:
        used[i] += 1
    return out


class Mixer:
    """구음장애 음성(own)과 일반 음성(gen)을 섞은 에폭 계획. 번호는 own 뒤에 gen을 이어 붙인 목록의 것이다.

    한 에폭을 blocks개로 나누고 토막 안에서만 섞는다."""

    def __init__(self, own, gen, tokens, seed, cap, share, gen_cap=1, blocks=4, alone=0.3, max_sec=28.0, speaker_cap=0):
        self.rows, self.tokens, self.n = own + gen, tokens, len(own)
        self.seed, self.cap, self.share, self.gen_cap, self.blocks, self.alone, self.max_sec = seed, cap, share, gen_cap, blocks, alone, max_sec
        self.own_s, self.gen_s = [sentences(r["text"]) for r in own], [sentences(r["text"]) for r in gen]
        self.who, self.speaker_cap = [r["speaker"] for r in own], speaker_cap
        self.own_used, self.gen_used, self.made = [0] * len(own), [0] * len(gen), []

    def join(self, idx, seed):
        got = plan_epoch([self.rows[i] for i in idx], [self.tokens[i] for i in idx], seed, 0, self.alone, self.max_sec)
        return [([idx[i] for i in ids], gaps) for ids, gaps in got]

    def epoch(self, e):
        while len(self.made) <= e:
            self.made.append(self.build(len(self.made)))
        return self.made[e]

    def build(self, e):
        before = list(self.own_used)
        picks = pick_capped(self.own_s, self.cap, self.own_used, self.who, self.speaker_cap)
        new, again = [i for i in picks if not before[i]], [i for i in picks if before[i]]
        old = list(self.gen_used)
        pool, at, out = pick_capped(self.gen_s, self.gen_cap, self.gen_used) if self.share else [], 0, []
        self.gen_used = old                                # 실제로 쓴 것만 아래에서 센다
        for b in range(self.blocks):
            part = [x for l in (new, again) for x in l[len(l) * b // self.blocks:len(l) * (b + 1) // self.blocks]]
            items = self.join(part, f"{self.seed}-{e}-{b}-own")
            want, k, extra = round(len(items) * self.share / (1 - self.share)), 0, []
            while len(extra) < want and at + k < len(pool):
                k = min(k + max(20, want - len(extra)), len(pool) - at)
                extra = self.join([self.n + i for i in pool[at:at + k]], f"{self.seed}-{e}-{b}-gen")
            if len(extra) < want:
                raise SystemExit(f"일반 음성이 모자란다: 에폭 {e}, 토막 {b}, {len(extra)}/{want}")
            extra = extra[:want]
            for ids, _ in extra:
                for i in ids:
                    self.gen_used[i - self.n] += 1
            at += k
            items += extra
            random.Random(f"{self.seed}-{e}-{b}").shuffle(items)
            out += items
        return out

