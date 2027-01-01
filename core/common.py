"""정답 정리, 숫자 읽기, 화자 묶기처럼 여러 단계가 함께 쓰는 함수. 표준 라이브러리만 쓴다."""
import json, os, re, unicodedata

# 음성, 목록, 모델, 결과를 모두 두는 작업 폴더. 저장소에는 올리지 않는다
ROOT = os.environ.get("STT_WORK") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")
SR = 16000


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_labels(root=None):
    """등급 4(인식 불가)는 쓰지 않는다."""
    rows = [r for r in read_jsonl(os.path.join(root or ROOT, "meta/labels.jsonl")) if r["grade"] != "4"]
    for r in rows:
        r["key"] = f"{r['dir']}__{r['stem']}"
    return rows


# ---- 한글과 숫자

ONSET = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
ONSET_CLASS = dict(zip(range(19), [0, 0, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7, 8, 8, 8, 0, 2, 5, 9]))
VOWEL_NEAR = {0: {2, 9}, 1: {5, 3, 7}, 2: {0}, 3: {1, 7}, 4: {6, 8, 14}, 5: {1, 7}, 6: {4}, 7: {3, 5}, 8: {4, 12},
              9: {0}, 10: {11, 15, 5}, 11: {10, 15, 5}, 12: {8}, 13: {18, 17}, 14: {4}, 15: {10, 11, 5}, 16: {20},
              17: {13}, 18: {13, 20}, 19: {20, 18}, 20: {16, 19}}
CODA_CLASS = [0, 1, 1, 1, 2, 2, 2, 3, 4, 1, 5, 4, 4, 4, 6, 4, 5, 6, 6, 3, 3, 7, 3, 3, 1, 3, 6, 3]


def jamo(ch):
    i = ord(ch) - 0xAC00
    return i // 588, i % 588 // 28, i % 28


def is_hangul(ch):
    return "가" <= ch <= "힣"


def syllable_distance(a, b):
    """발음이 얼마나 다른지. 0이면 같은 글자, 작을수록 비슷하다."""
    if a == b:
        return 0.0
    (o1, v1, c1), (o2, v2, c2) = jamo(a), jamo(b)
    d = 0.0 if o1 == o2 else 0.6 if ONSET_CLASS[o1] == ONSET_CLASS[o2] else 1.6
    d += 0.0 if v1 == v2 else 0.6 if v2 in VOWEL_NEAR[v1] else 1.8
    d += 0.0 if c1 == c2 else 0.2 if CODA_CLASS[c1] == CODA_CLASS[c2] else 0.8
    return max(d, 0.1)


DIGIT = "영일이삼사오육칠팔구"
NATIVE_TEN = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
NATIVE_ONE = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
NATIVE_UNIT = ("시간", "시", "살", "개", "명", "잔", "병", "마리", "달", "장", "권", "대", "가지", "사람", "그릇")
LETTER = dict(zip("abcdefghijklmnopqrstuvwxyz",
                  "에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 제트".split()))
ENGLISH = {"sorry": "쏘리", "sore": "쏘어", "apology": "어팔러지", "calendar": "캘린더", "company": "컴퍼니",
           "song": "송", "save": "세이브", "your": "유어", "life": "라이프", "can": "캔", "may": "메이", "sounding": "사운딩"}


def sino(n):
    if n == 0:
        return "영"
    out = ""
    for unit, name in ((10 ** 8, "억"), (10 ** 4, "만")):
        if n >= unit:
            head = sino(n // unit)
            out += ("" if head == "일" and name == "만" else head) + name
            n %= unit
    for unit, name in ((1000, "천"), (100, "백"), (10, "십")):
        if n >= unit:
            out += ("" if n // unit == 1 else DIGIT[n // unit]) + name
            n %= unit
    return out + (DIGIT[n] if n else "")


def read_number(digits, after):
    digits = digits.replace(",", "")
    if len(digits) > 1 and digits[0] == "0":
        return "".join("공" if d == "0" else DIGIT[int(d)] for d in digits)
    n = int(digits)
    after = after.lstrip()
    if after.startswith("개월"):
        return sino(n)
    if after.startswith("월") and n in (6, 10):
        return {6: "유", 10: "시"}[n]
    if 0 < n < 100 and after.startswith(NATIVE_UNIT):
        return "스무" if n == 20 else NATIVE_TEN[n // 10] + NATIVE_ONE[n % 10]
    return sino(n)


def spoken(word, following=""):
    """숫자와 영문을 읽는 소리로 바꾸고 한글만 남긴다."""
    text = word + " " + following
    text = re.sub(r"\d[\d,]*", lambda m: read_number(m[0], text[m.end():]) if m.start() < len(word) else m[0], text)
    text = text[:len(text) - len(following) - 1] if following else text.rstrip()

    def english(m):
        w = m[0]
        return ENGLISH.get(w.lower()) or "".join(LETTER[c] for c in w.lower())
    return "".join(c for c in re.sub(r"[A-Za-z]+", english, text) if is_hangul(c))


# ---- 전사 기호

def clean_markup(text):
    text = unicodedata.normalize("NFC", text).replace("_x000D_", " ").replace("＋", "+").replace("？", "?").replace("．", ".")
    text = re.sub(r"(에스)\s*\(SNS\)", r"\1", text)                             # 에스엔에스(SNS)는 두 번 읽지 않는다
    text = re.sub(r"\(([^()]*)\)\s*/\s*\(([^()]*)\)", r" \1 ", text)          # (표준)/(실제 발음)은 앞의 것을 쓴다
    text = re.sub(r"(?<![A-Za-z])[nbuolNBUOL]/", " ", text)                    # 잡음, 숨소리 등의 표시
    text = re.sub(r"(?<!\S)[nbuol](?!\S)", " ", text)
    text = re.sub(r"[()<>/~]", " ", text)
    text = re.sub(r"\+(?=\S)", "+ ", text)
    text = re.sub(r"([.?!…])(?=[^\s.?!…'\"’”,])", r"\1 ", text)               # 문장이 붙어 쓰인 곳
    return re.sub(r"\s+", " ", text).strip()


def parse_words(text):
    """[{orth, spoken, frag, unsure, end}]. frag는 말을 더듬거나 고쳐 말하기 전의 토막이다."""
    tokens, words = clean_markup(text).split(" "), []
    for i, token in enumerate(tokens):
        orth = token.replace("+", "").replace("*", "")
        sound = spoken(orth, " ".join(tokens[i + 1:i + 2]))
        if not sound:
            if words and re.search(r"[.?!…]", token):
                words[-1]["end"] = True
                words[-1]["orth"] += re.sub(r"[^.?!…]", "", token)
            continue
        words.append(dict(orth=orth, spoken=sound, frag="+" in token, unsure="*" in token,
                          end=bool(re.search(r"[.?!…][\"'’”]*$", orth))))
    drop = set()
    for i, w in enumerate(words[:-1]):
        if not w["frag"]:
            continue
        a, b = w["spoken"], words[i + 1]["spoken"]
        if b.startswith(a) or (len(a) <= 2 and jamo(a[0])[0] == jamo(b[0])[0]) or (len(a) > 1 and a[:-1] and b.startswith(a[:-1])):
            drop.add(i)
        elif a.endswith(b):
            drop.add(i + 1)
    for i, w in enumerate(words):
        w["keep"] = i not in drop
    return words


def normalize(text):
    """점수를 잴 때 쓰는 형태: 한글 소리만, 띄어쓰기 유지."""
    tokens = clean_markup(text).replace("*", "").replace("+", "").split(" ")
    return " ".join(s for s in (spoken(t, " ".join(tokens[i + 1:i + 2])) for i, t in enumerate(tokens)) if s)


def sentences(text):
    out, cur = [], ""
    for w in parse_words(text):
        if w["keep"]:
            cur += w["spoken"]
        if w["end"] and cur:
            out.append(cur)
            cur = ""
    return out + ([cur] if cur else [])


# ---- 화자

def speaker_groups(rows):
    """이름 약자와 성별이 같고 나이가 5살 안쪽(또는 나이 모름)이면 같은 사람일 수 있으므로 한 묶음으로 둔다."""
    people = sorted({r["speaker"] for r in rows})
    parent = {p: p for p in people}

    def find(p):
        while parent[p] != p:
            p = parent[p]
        return p
    info = {p: p.split("-") for p in people}
    for i, a in enumerate(people):
        for b in people[i + 1:]:
            (_, n1, s1, a1, _), (_, n2, s2, a2, _) = info[a], info[b]
            if n1 == n2 and s1 == s2 and ("99" in (a1, a2) or abs(int(a1) - int(a2)) <= 5):
                parent[find(b)] = find(a)
    return {p: find(p) for p in people}
