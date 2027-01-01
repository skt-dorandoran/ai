"""받아쓰기와 채점. 학습 중 검증과 evaluate/decode.py가 같은 코드를 쓴다."""
import collections, math

from common import SR, normalize

SMALL = "openai/whisper-small"
REVISION = {SMALL: "973afd24965f72e36ca33b3055d56a652f456b4d"}


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def errors(reference, heard):
    """(글자 오류, 글자 수, 낱말 오류, 낱말 수). 숫자와 영문은 읽는 소리로 바꾸고 문장부호는 뺀다."""
    r, h = normalize(reference), normalize(heard)
    a, b = r.replace(" ", ""), h.replace(" ", "")
    return distance(a, b), len(a), distance(r.split(), h.split()), len(r.split())


def report(rows):
    """더듬은 말을 뺀 정답과 그대로 적은 정답 가운데 오류가 적은 쪽을 쓴다. Whisper는 더듬은 말을 흔히 생략한다."""
    table = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for r in rows:
        best = min((errors(r["text"], r["heard"]), errors(r["text_verbatim"], r["heard"])), key=lambda e: e[0] / max(1, e[1]))
        keys = ["전체", f"등급 {r['grade']}", f"종류 {r['kind']}"]
        if r.get("sentence"):
            keys += [f"문장 {r['sentence']}", f"문장 {r['sentence']}, 등급 {r['grade']}"]
        for key in keys:
            t = table[key]
            for i, v in enumerate((1, *best, bool(r.get("capped")))):
                t[i] += v
    return {k: dict(pieces=n, cer=round(100 * ce / max(1, cn), 2), wer=round(100 * we / max(1, wn), 2), capped=cap)
            for k, (n, ce, cn, we, wn, cap) in sorted(table.items())}


def token_cap(sec):
    """말 길이에 맞춘 최대 토큰 수. 같은 말을 끝없이 되풀이하는 것을 막는다. 가장 빠른 정답도 이 한도의 3분의 2를 넘지 않는다."""
    return min(440, 30 + math.ceil(10 * sec))


def transcribe(model, processor, waves):
    """[(글, 최대 길이에 걸렸는지)]. 조각마다 자기 길이에 맞는 한도를 쓰므로 묶는 순서가 결과를 바꾸지 않는다."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    from transformers.utils import logging
    logging.set_verbosity_error()                      # 묶음마다 되풀이되는 안내문을 끈다
    device = model.device
    caps = torch.tensor([token_cap(len(w) / SR) for w in waves], device=device)
    x = processor.feature_extractor(waves, sampling_rate=SR, return_tensors="pt", return_attention_mask=True, device=str(device))
    prompt = 4                                         # 시작, 한국어, 받아쓰기, 타임스탬프 없음

    class Cap(StoppingCriteria):
        def __call__(self, ids, scores, **_):
            return ids.shape[1] - prompt >= caps
    with torch.inference_mode():
        ids = model.generate(x.input_features.to(device, model.dtype), attention_mask=x.attention_mask.to(device), language="ko",
                             task="transcribe", return_timestamps=False, num_beams=1, do_sample=False, use_cache=True,
                             max_new_tokens=int(caps.max()), stopping_criteria=StoppingCriteriaList([Cap()]))
    texts = processor.batch_decode(ids, skip_special_tokens=True)
    special = processor.tokenizer.eos_token_id
    used = [sum(t < special for t in row) for row in ids.tolist()]
    return [(t.strip(), u >= int(c)) for t, u, c in zip(texts, used, caps)]
