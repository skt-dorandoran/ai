"""인코더와 디코더를 다른 비율로 섞어((1-a)*원래 + a*파인튜닝) 받아쓴다. 임베딩과 출력층은 묶여 있으므로 디코더 비율을 따른다. 다시 실행하면 이어서 한다.

  python evaluate/decode.py --tuned <학습한 모델> --mix 0.5,0.5 0.875,0.125 1,0 --pack dev --part dev     (인코더, 디코더) 비율
  python evaluate/decode.py --tuned <학습한 모델> --mix 0.875,0.125 0,0 --decode beam5 greedy --pack test --sentence unseen
  비율 0,0은 원래 모델이다. 조각별 결과는 work/results/<이름>_e<인코더>_d<디코더>_<방법>.jsonl에 남는다
  --decode greedy     core/score.py 그대로
  --decode beam5      빔 서치 5. 길이 한도는 greedy와 같다
  --decode fallback   온도 0에서 시작해 되풀이(압축률)나 낮은 확률이면 0.2씩 올려 다시 받아쓴다. 한 조각씩 돈다
  --speed 64 --device cpu   목록에서 고르게 뽑은 조각을 하나씩 받아써 시간만 잰다(work/results/speed.jsonl)
  --save <폴더>       섞은 모델을 남긴다
"""
import argparse, json, os, shutil, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{os.path.dirname(HERE)}/core")
from common import ROOT, SR, read_jsonl
from packs import Sounds, load_rows
from score import report, token_cap, transcribe

OUT = f"{ROOT}/results"
KEEP = ("id", "text", "text_verbatim", "grade", "kind", "sentence", "sec", "speaker", "script")
# transformers가 권하는 값. 압축률은 글자가 아니라 토큰으로 재므로 OpenAI 구현의 2.4가 아니라 1.35다
FALLBACK = dict(temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=1.35, logprob_threshold=-1.0)


def decode(model, processor, waves, how):
    """score.transcribe와 같은 입력, 같은 길이 한도로 받아쓰되 찾는 방법만 바꾼다."""
    if how == "greedy":
        return transcribe(model, processor, waves)
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    from transformers.utils import logging
    logging.set_verbosity_error()
    assert how == "beam5" or len(waves) == 1
    caps = torch.tensor([token_cap(len(w) / SR) for w in waves], device=model.device)
    x = processor.feature_extractor(waves, sampling_rate=SR, return_tensors="pt", return_attention_mask=True, device=str(model.device))

    class Cap(StoppingCriteria):
        def __call__(self, ids, scores, **_):
            return ids.shape[1] - 4 >= caps.repeat_interleave(ids.shape[0] // len(caps))
    more = dict(num_beams=5, do_sample=False) if how == "beam5" else dict(num_beams=1, **FALLBACK)
    with torch.inference_mode():
        ids = model.generate(x.input_features.to(model.device, model.dtype), attention_mask=x.attention_mask.to(model.device), language="ko",
                             task="transcribe", return_timestamps=False, use_cache=True, max_new_tokens=int(caps.max()),
                             stopping_criteria=StoppingCriteriaList([Cap()]), **more)
    texts = processor.batch_decode(ids, skip_special_tokens=True)
    used = [sum(t < processor.tokenizer.eos_token_id for t in row) for row in ids.tolist()]
    return [(t.strip(), u >= int(c)) for t, u, c in zip(texts, used, caps)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=f"{ROOT}/base", help="원래 whisper-small 폴더")
    p.add_argument("--tuned", required=True)
    p.add_argument("--mix", nargs="+", required=True)
    p.add_argument("--pack", help="work/packed/<이름>")
    p.add_argument("--part", help="검증 묶음에서 쓸 부분: dev, dev2, seen, general")
    p.add_argument("--sentence", help="시험 묶음에서 쓸 문장: unseen, partial, seen")
    p.add_argument("--tag", help="결과 파일 이름의 앞부분. 주지 않으면 묶음과 부분의 이름")
    p.add_argument("--decode", nargs="+", choices=("greedy", "beam5", "fallback"), default=["greedy"])
    p.add_argument("--save")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--speed", type=int)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    import torch
    os.makedirs(OUT, exist_ok=True)
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    load = lambda d: WhisperForConditionalGeneration.from_pretrained(d, dtype=torch.float32).eval()
    model, base = load(a.tuned), load(a.base).state_dict()
    tuned = {k: v.clone() for k, v in model.state_dict().items()}
    assert base.keys() == tuned.keys() and all(base[k].shape == tuned[k].shape for k in base)
    assert all(k.startswith(("model.encoder.", "model.decoder.", "proj_out.")) for k in base)

    def mixed(ae, ad):
        out = {}
        for k, v in tuned.items():
            x = ae if k.startswith("model.encoder.") else ad
            out[k] = base[k] if x == 0 else v if x == 1 or not v.is_floating_point() else torch.lerp(base[k], v, x)
        return out
    mixes = [tuple(float(x) for x in m.split(",")) for m in a.mix]
    if a.save:
        assert len(mixes) == 1 and not os.path.exists(a.save)
        model.load_state_dict(mixed(*mixes[0]))
        model.save_pretrained(a.save)
        for f in ("processor_config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"):
            shutil.copyfile(f"{a.tuned}/{f}", f"{a.save}/{f}")
        return
    processor = WhisperProcessor.from_pretrained(a.tuned)
    wave, tag = Sounds(a.pack), a.tag or "_".join(x for x in (a.pack, a.part, a.sentence) if x)
    rows = sorted((r for r in load_rows(a.pack) if a.part in (None, r.get("part")) and a.sentence in (None, r.get("sentence"))), key=lambda r: r["sec"])
    if not rows:
        sys.exit("고른 조각이 없다")
    for ae, ad in mixes:
        model.to("cpu", torch.float32).load_state_dict(mixed(ae, ad))
        model.to(a.device, torch.float16 if a.device == "mps" else torch.float32)
        for how in a.decode:
            if a.speed:
                part = rows[len(rows) // a.speed // 2::len(rows) // a.speed][:a.speed]
                decode(model, processor, [wave(part[0])], how)             # 첫 실행의 준비 시간은 뺀다
                took = []
                for r in part:
                    w, began = wave(r), time.time()
                    decode(model, processor, [w], how)
                    took.append(time.time() - began)
                took.sort()
                line = dict(ae=ae, ad=ad, decode=how, device=a.device, pieces=len(part), sound=round(sum(r["sec"] for r in part) / len(part), 2),
                            mean=round(sum(took) / len(took), 3), median=round(took[len(took) // 2], 3), p95=round(took[int(len(took) * .95)], 3))
                print(line, flush=True)
                with open(f"{OUT}/speed.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                continue
            log = f"{OUT}/{tag}_e{round(ae * 1000):04d}_d{round(ad * 1000):04d}_{how}.jsonl"
            old = read_jsonl(log) if os.path.exists(log) else []
            done = {r["id"] for r in old}
            todo = [r for r in rows if r["id"] not in done]
            size, began = 1 if how == "fallback" else a.batch, time.time()
            with open(log, "a", encoding="utf-8") as f:
                for i in range(0, len(todo), size):
                    part = todo[i:i + size]
                    torch.manual_seed(7)
                    for r, (heard, capped) in zip(part, decode(model, processor, [wave(r) for r in part], how)):
                        old.append({k: r.get(k) for k in KEEP} | dict(heard=heard, capped=capped, ae=ae, ad=ad, decode=how))
                        f.write(json.dumps(old[-1], ensure_ascii=False) + "\n")
                    f.flush()
            v = report(old)["전체"]
            print(f"ae={ae} ad={ad} {how} {len(todo)}조각 {time.time() - began:.0f}초 CER {v['cer']} WER {v['wer']} 한도 {v['capped']}", flush=True)


if __name__ == "__main__":
    main()
