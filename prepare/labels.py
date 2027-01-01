"""원본 정답(JSON)을 읽어 녹음마다 한 줄인 목록을 만든다. 원본은 읽기만 한다.

  python prepare/labels.py <원본 폴더>     → work/meta/labels.jsonl
원본 폴더에는 label_data/<장애 종류>/*.json과 voice_data/<장애 종류>/*.wav가 있다. 파일 이름의 첫 글자가 발음 등급이다.
"""
import collections, json, os, re, sys, unicodedata
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from common import ROOT

NAME = re.compile(r"\d_ID-(\d\d)-(\d\d)-(\w)-([A-Z]+)-(.*?)-([MF])-(\d+)-([A-Z]+)")
SOURCE = os.path.join(sys.argv[1], "label_data")
nfc = lambda s: unicodedata.normalize("NFC", s)


def read(item):
    folder, name = item
    row = dict(dir=nfc(folder), stem=nfc(name)[:-5], grade=name[0])
    with open(f"{SOURCE}/{folder}/{name}", encoding="utf-8-sig") as f:
        label = json.load(f)
    row.update(sec=float(label.get("playTime") or 0), text=label.get("Transcript", ""))
    m = NAME.match(row["stem"])
    if not m:
        return row | dict(error="이름 형식이 다름")
    return row | dict(speaker="-".join(m[i] for i in (2, 4, 6, 7, 8)), script=m[5])


if __name__ == "__main__":
    files = [(d, f) for d in sorted(os.listdir(SOURCE)) if not d.startswith(".")
             for f in sorted(os.listdir(f"{SOURCE}/{d}")) if f.endswith(".json") and not f.startswith("._")]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(read, files))
    good = [r for r in rows if "error" not in r]
    os.makedirs(f"{ROOT}/meta", exist_ok=True)
    with open(f"{ROOT}/meta/labels.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in good)
    print("녹음", len(good), "이름을 읽지 못함", len(rows) - len(good), "화자", len({r["speaker"] for r in good}),
          "등급", dict(sorted(collections.Counter(r["grade"] for r in good).items())))
