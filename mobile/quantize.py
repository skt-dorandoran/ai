"""convert.py가 만든 float32 ONNX를 여러 방식으로 int8로 줄인다.  python mobile/quantize.py work/mobile

  int8       sherpa-onnx 기본 방식. MatMul만, 텐서마다 배율 하나
  int8pc     MatMul만, 채널마다 배율
  int8all(pc) 디코더의 임베딩과 출력층까지
"""
import glob, os, sys
import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

os.chdir(sys.argv[1])
m = onnx.load("decoder.onnx"); g = m.graph
# 출력층을 weight @ x^T 대신 x @ weight^T로 두면 가중치가 뒤쪽 입력이 되어 int8로 줄일 수 있다
init, maker = {i.name: i for i in g.initializer}, {o: n for n in g.node for o in n.output}
emb = "textDecoder.token_embedding.weight"
same = {emb} | {n.output[0] for n in g.node if n.op_type == "Identity" and n.input[0] == emb}
out, = [n for n in g.node if n.op_type == "MatMul" and n.input[0] in same]
flip = maker[out.input[1]]
unflip, = [n for n in g.node if out.output[0] in n.input]
assert flip.op_type == unflip.op_type == "Transpose"
g.initializer.append(onnx.numpy_helper.from_array(np.ascontiguousarray(onnx.numpy_helper.to_array(init[emb]).T), "lm_head"))
at = list(g.node).index(unflip)
g.node.insert(at, onnx.helper.make_node("MatMul", [flip.input[0], "lm_head"], [unflip.output[0]], name="lm_head_matmul"))
for n in (unflip, out, flip, *[n for n in g.node if n.op_type == "Identity" and n.input[0] == emb]):
    g.node.remove(n)                                    # Identity가 남으면 float32 임베딩도 남는다
onnx.save(m, "decoder-flip.onnx")
for name, src, ops, per in (("encoder.int8", "encoder", ["MatMul"], False), ("encoder.int8pc", "encoder", ["MatMul"], True),
                            ("decoder.int8", "decoder", ["MatMul"], False), ("decoder.int8pc", "decoder", ["MatMul"], True),
                            ("decoder.int8all", "decoder-flip", ["MatMul", "Gather"], False), ("decoder.int8allpc", "decoder-flip", ["MatMul", "Gather"], True)):
    if os.path.exists(f"{name}.onnx"):
        continue
    quantize_dynamic(f"{src}.onnx", f"{name}.onnx", op_types_to_quantize=ops, per_channel=per, weight_type=QuantType.QInt8)
os.remove("decoder-flip.onnx")
for f in sorted(glob.glob("*")):
    print(f"{f} {os.path.getsize(f) / 1e6:.1f}MB")
