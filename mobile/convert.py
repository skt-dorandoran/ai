"""섞은 모델(HF 형식)을 sherpa-onnx 1.12.24가 읽는 Whisper ONNX로 바꾼다. Python 3.9, torch 2.8.0, onnxruntime 1.19.2.

  python mobile/convert.py --hf work/mixed --exporter <sherpa-onnx v1.12.24의 scripts/whisper/export-onnx.py> --out work/mobile
원본 폴더는 읽기만 한다. 옮긴 모델의 출력이 원본과 같은지 확인한 뒤에만 내보낸다.
"""
import argparse, importlib.util, os, sys
import numpy as np
import torch, whisper
from safetensors.torch import load_file
from whisper.model import ModelDimensions, Whisper, disable_sdpa

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from packs import Sounds, load_rows

p = argparse.ArgumentParser()
p.add_argument("--hf", required=True); p.add_argument("--exporter", required=True)
p.add_argument("--out", required=True); p.add_argument("--pack", default="dev", help="원본과 비교할 음성 묶음")
a = p.parse_args()
torch.set_grad_enabled(False)

NAMES = [("model.", ""), ("encoder.layers.", "encoder.blocks."), ("decoder.layers.", "decoder.blocks."),
         (".self_attn_layer_norm.", ".attn_ln."), (".encoder_attn_layer_norm.", ".cross_attn_ln."), (".final_layer_norm.", ".mlp_ln."),
         (".self_attn.", ".attn."), (".encoder_attn.", ".cross_attn."), (".q_proj.", ".query."), (".k_proj.", ".key."),
         (".v_proj.", ".value."), (".out_proj.", ".out."), (".fc1.", ".mlp.0."), (".fc2.", ".mlp.2."),
         ("encoder.layer_norm.", "encoder.ln_post."), ("decoder.layer_norm.", "decoder.ln."),
         ("decoder.embed_tokens.", "decoder.token_embedding."), ("embed_positions.weight", "positional_embedding")]


def rename(k):
    for x, y in NAMES:
        k = k.replace(x, y, 1)
    return k


from transformers import WhisperConfig, WhisperForConditionalGeneration
cfg = WhisperConfig.from_pretrained(a.hf)
hf = load_file(f"{a.hf}/model.safetensors")
state = {rename(k): v.float() for k, v in hf.items() if k != "proj_out.weight"}
model = Whisper(ModelDimensions(cfg.num_mel_bins, cfg.max_source_positions, cfg.d_model, cfg.encoder_attention_heads, cfg.encoder_layers,
                                cfg.vocab_size, cfg.max_target_positions, cfg.d_model, cfg.decoder_attention_heads, cfg.decoder_layers)).eval()
missing, extra = model.load_state_dict(state, strict=False)
assert not extra and set(missing) <= {"encoder.positional_embedding"}, (missing, extra)
print("이름이 바뀐 가중치", len(state), "빠진 것", missing, "남은 것", extra)

# 같은 입력에서 원본과 같은지
ref = WhisperForConditionalGeneration.from_pretrained(a.hf, dtype=torch.float32).eval()
tok = whisper.tokenizer.get_tokenizer(True, num_languages=99, language="ko", task="transcribe")
first = list(tok.sot_sequence_including_notimestamps)
worst, same, files = 0.0, 0, [r for r in sorted(load_rows(a.pack), key=lambda r: r["id"]) if r.get("part", "dev") == "dev"][::14][:32]
sounds = Sounds(a.pack)
for f in files:
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(sounds(f)))[None]
    x, y = model.encoder(mel), ref.model.encoder(mel).last_hidden_state
    ids = torch.tensor([first])
    for _ in range(60):
        p1, p2 = model.decoder(ids, x)[:, -1], ref(encoder_outputs=(y,), decoder_input_ids=ids).logits[:, -1]
        assert torch.isfinite(p1).all() and torch.isfinite(p2).all()   # NaN이면 비교가 통과한 것처럼 보인다
        worst = max(worst, (p1 - p2).abs().max().item())
        n1, n2 = p1.argmax(-1), p2.argmax(-1)
        if n1 != n2 or n1 == tok.eot:
            break
        ids = torch.cat([ids, n1[None]], 1)
    same += bool(n1 == n2)
print(f"원본과 토큰이 모두 같은 조각 {same}/{len(files)}, 로짓 최대 차이 {worst:.2e}")
assert same == len(files) and len(files) == 32

os.makedirs(a.out, exist_ok=True); os.chdir(a.out)
spec = importlib.util.spec_from_file_location("exporter", a.exporter)
ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
ex.load_model = lambda name: model
ex.quantize_dynamic = lambda **k: None               # int8은 quantize.py에서 여러 방식으로 만든다
sys.argv = ["export", "--model", "small"]
with disable_sdpa():                                    # SDPA는 추적할 때의 토큰 수로 causal 여부가 굳는다
    ex.main()
    os.rename("small-encoder.onnx", "encoder.onnx"); os.rename("small-decoder.onnx", "decoder.onnx"); os.rename("small-tokens.txt", "tokens.txt")
