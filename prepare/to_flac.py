"""원본 WAV를 16kHz 모노 16비트 FLAC으로 바꾼다. 원본은 읽기만 하고, 다시 실행하면 이어서 한다.

  python prepare/to_flac.py <원본 폴더>    → work/audio_flac/<장애 종류>__<파일 이름>.flac
"""
import collections, os, subprocess, sys, unicodedata
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from common import ROOT, SR, load_labels

SOURCE, OUT = os.path.join(sys.argv[1], "voice_data"), f"{ROOT}/audio_flac"
nfc = lambda s: unicodedata.normalize("NFC", s)


def convert(item):
    source, key = item
    target = f"{OUT}/{key}.flac"
    if os.path.exists(target):
        return "있음"
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", source, "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16",
                        "-c:a", "flac", "-f", "flac", target + ".part"], capture_output=True)
    if r.returncode:
        return "실패"
    os.replace(target + ".part", target)
    return "변환"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    want, jobs = {r["key"] for r in load_labels()}, []
    for d in sorted(os.listdir(SOURCE)):
        if not d.startswith("."):
            for f in sorted(os.listdir(f"{SOURCE}/{d}")):
                key = f"{nfc(d)}__{nfc(f)[:-4]}"
                if f.endswith(".wav") and not f.startswith("._") and key in want:
                    jobs.append((f"{SOURCE}/{d}/{f}", key))
    with ThreadPoolExecutor(4) as pool:
        print("정답", len(want), dict(collections.Counter(pool.map(convert, jobs))))
