"""tokens.txt의 바이트 하나를 글자 하나(U+0100 + 값)로 바꾼다.  python mobile/bytetokens.py work/mobile

sherpa-onnx 1.12.24는 토큰을 하나씩 글로 바꾸면서 완성되지 않은 UTF-8을 지운다(offline-recognizer-whisper-impl.h의 Convert).
한글 한 글자가 토큰 두세 개로 나뉘면 그 글자가 사라진다. 바꾼 글자는 늘 완성된 UTF-8이라 남고, 받은 쪽에서 decode로 되돌린다.
"""
import base64, os, sys


def decode(text):
    return bytes(ord(c) - 0x100 for c in text if 0x100 <= ord(c) < 0x200).decode("utf-8", "ignore")


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    lines = [l.split() for l in open("tokens.txt") if l.strip()]
    raw = [base64.b64decode(t) for t, _ in lines]
    mapped = ["".join(chr(0x100 + b) for b in r) for r in raw]
    assert all(bytes(ord(c) - 0x100 for c in m) == r for m, r in zip(mapped, raw))
    with open("tokens.bytes.txt", "w") as f:
        f.writelines(f"{base64.b64encode(m.encode()).decode()} {i}\n" for m, (_, i) in zip(mapped, lines))
    print(len(lines), "토큰")
