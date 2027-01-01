"""긴 녹음과 긴 정답을 맞추는 CTC 정렬과 자를 위치 고르기. numba가 없으면 순수 파이썬으로 돈다(시험용)."""
import math

try:
    from numba import njit
except ImportError:
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)
import numpy as np

FLOOR = -6.0           # 글자 하나가 줄 수 있는 최대 손해. 발음이 크게 다른 글자 때문에 정렬 전체가 밀리지 않게 한다
GARBAGE = -5.0         # 정답에 없는 말을 빈칸으로 넘길 때 프레임마다 드는 손해
SKIP_CHAR = -4.0       # 정답 문장을 통째로 건너뛸 때 글자마다 드는 손해
SKIP_BASE = -10.0
UNREAD_CHAR = -2.0     # 녹음이 끝날 때까지 읽지 않은 글자마다 드는 손해. 발음이 나쁜 녹음을 중간에 포기하지 않게 한다
STAY, NEXT, JUMP, SKIP = 0, 1, 2, 3


@njit(cache=False)
def viterbi(emit, blank, garbage, tokens, skip_from, skip_cost, band):
    """상태 2k는 글자 사이 빈칸, 2k+1은 k번째 글자. 문장 경계의 빈칸끼리는 건너뛸 수 있다.
    band 안쪽만 계산하고, 음성이 먼저 끝나면 남은 정답은 읽지 않은 것으로 본다."""
    T, S = emit.shape[0], 2 * len(tokens) + 1
    B = min(band, S)
    back = np.zeros((T, B), np.uint8)
    lows = np.zeros(T, np.int64)
    prev = np.full(B, -np.inf, np.float64)
    prev[0] = 0.0
    low = 0
    for t in range(T):
        best = 0
        for j in range(B):
            if prev[j] > prev[best]:
                best = j
        new_low = min(max(low, low + best - B // 2), S - B)
        cur = np.full(B, -np.inf, np.float64)
        b = max(blank[t], garbage[t])
        for j in range(B):
            s = new_low + j
            i = s - low
            v = prev[i] if 0 <= i < B else -np.inf
            step = STAY
            if 1 <= i <= B and prev[i - 1] > v:
                v, step = prev[i - 1], NEXT
            if s % 2 == 1 and s >= 3 and 2 <= i <= B + 1 and tokens[s // 2] != tokens[s // 2 - 1] and prev[i - 2] > v:
                v, step = prev[i - 2], JUMP
            cur[j] = v + (b if s % 2 == 0 else max(emit[t, tokens[s // 2]], FLOOR))
            back[t, j] = step
            if s % 2 == 0 and skip_from[s // 2] >= 0:
                k = 2 * skip_from[s // 2] - new_low
                if k >= 0 and cur[k] + skip_cost[s // 2] > cur[j]:
                    cur[j] = cur[k] + skip_cost[s // 2]
                    back[t, j] = SKIP
        lows[t] = new_low
        low = new_low
        prev = cur
    j, top = 0, -np.inf
    for i in range(B):
        v = prev[i] + UNREAD_CHAR * (len(tokens) - (low + i + 1) // 2)
        if v > top:
            j, top = i, v
    s = low + j
    path = np.zeros(T, np.int64)
    for t in range(T - 1, -1, -1):
        step = back[t, s - lows[t]]
        while step == SKIP:
            s = 2 * skip_from[s // 2]
            step = back[t, s - lows[t]]
        path[t] = s
        s -= step
    return path


def align(emit, blank, garbage, tokens, sentence_ends, band=4000):
    """글자마다 (시작 프레임, 끝 프레임, 점수)를 준다. 읽지 않은 글자는 None이다."""
    n = len(tokens)
    skip_from = np.full(n + 1, -1, np.int64)
    skip_cost = np.zeros(n + 1)
    last = 0
    for e in sentence_ends:
        if e > last and 2 * (e - last) < band // 4:
            skip_from[e], skip_cost[e] = last, SKIP_BASE + SKIP_CHAR * (e - last)
        last = e
    path = viterbi(emit, blank, garbage, np.asarray(tokens, np.int64), skip_from, skip_cost, band)
    spans = [None] * n
    t, T = 0, len(path)
    while t < T:
        u = t
        while u < T and path[u] == path[t]:
            u += 1
        if path[t] % 2:
            k = int(path[t] // 2)
            spans[k] = (t, u, float(emit[t:u, tokens[k]].max()))
        t = u
    filler = (path % 2 == 0) & (garbage > blank)
    return spans, filler


def word_times(words, spans, hop):
    """낱말마다 시작, 끝(초), 점수, 못 찾은 글자 수."""
    out, k = [], 0
    for i, w in enumerate(words):
        part = spans[k:k + len(w["spoken"])]
        k += len(w["spoken"])
        got = [p for p in part if p]
        if len(got) * 2 >= len(part) and got:
            out.append(dict(i=i, start=got[0][0] * hop, end=got[-1][1] * hop, scores=[p[2] for p in got],
                            missing=len(part) - len(got)))
        else:
            out.append(None)
    return out


def cut(words, times, low=3.0, high=20.0, hard=28.0, target=9.0, long_gap=3.0):
    """낱말을 3~20초 조각으로 묶는다. 쉬는 곳과 문장 끝을 먼저 고른다. [(첫 낱말, 끝 낱말+1)]"""
    pieces, runs, run = [], [], []
    for i, t in enumerate(times):
        if t is None or (run and t["start"] - times[run[-1]]["end"] > long_gap):
            if run:
                runs.append(run)
            run = []
        if t is not None:
            run.append(i)
    if run:
        runs.append(run)
    for run in runs:
        a = 0
        while a < len(run):
            begin = times[run[a]]["start"]
            if times[run[-1]]["end"] - begin <= target:
                pieces.append((run[a], run[-1] + 1))
                break
            best, choice, fallback = -math.inf, None, a + 1
            for b in range(a + 1, len(run) + 1):
                length = times[run[b - 1]]["end"] - begin
                if length > hard:
                    break
                fallback = b
                if length > high and choice:
                    break
                gap = times[run[b]]["start"] - times[run[b - 1]]["end"] if b < len(run) else 1.0
                rest = times[run[-1]]["end"] - times[run[b]]["start"] if b < len(run) else low
                score = (min(gap, 0.6) * 2 + (0.8 if words[run[b - 1]]["end"] else 0) - abs(length - target) * 0.06
                         - (2 if length < low else 0) - (0.5 if rest < low else 0) - (1.5 if gap < 0.08 else 0))
                if score > best:
                    best, choice = score, b
            choice = choice or fallback
            pieces.append((run[a], run[choice - 1] + 1))
            a = choice
    return pieces
