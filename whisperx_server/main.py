import os
import shutil
import subprocess
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo

# winget으로 설치된 ffmpeg PATH 자동 등록 (Windows)
_winget_links = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Links")
if os.path.isdir(_winget_links):
    os.environ["PATH"] = _winget_links + os.pathsep + os.environ.get("PATH", "")

from dotenv import load_dotenv

# torch, whisperx가 환경변수를 읽기 전에 .env를 먼저 불러온다
load_dotenv()

# 통화 음성을 다루므로 라이브러리의 사용 통계 외부 전송을 끈다
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import torch
import whisperx
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from whisperx.utils import LANGUAGES
import uvicorn

# ── 설정 ─────────────────────────────────────────────────────────────────────
# .env에 값이 비어 있는 항목은 기본값을 사용한다
MODEL_SIZE   = os.getenv("MODEL_SIZE") or "large-v2"
LANGUAGE     = os.getenv("LANGUAGE") or "ko"
PORT         = int(os.getenv("PORT") or 8000)
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"
KST          = ZoneInfo("Asia/Seoul")
SAMPLE_RATE  = 16000

MAX_UPLOAD_MB     = int(os.getenv("MAX_UPLOAD_MB") or 25)
MAX_AUDIO_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS") or 600)
DECODE_TIMEOUT    = 30

if LANGUAGE not in LANGUAGES:
    raise ValueError(f"지원하지 않는 LANGUAGE 값입니다: {LANGUAGE}")

# ── 앱 ───────────────────────────────────────────────────────────────────────
model: Any = None
# whisperx 파이프라인은 내부 상태를 바꾸므로 한 번에 한 요청만 처리한다
model_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global model
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg를 찾을 수 없습니다. 설치 후 다시 실행해 주세요.")
    print(f"[startup] 모델 로딩: {MODEL_SIZE} / device={DEVICE} / compute={COMPUTE_TYPE}")
    model = whisperx.load_model(
        MODEL_SIZE,
        DEVICE,
        compute_type=COMPUTE_TYPE,
        language=LANGUAGE,
    )
    print("[startup] 모델 로딩 완료")
    yield


app = FastAPI(title="WhisperX STT Server", version="1.0.0", lifespan=lifespan)


def decode_wav(content: bytes) -> np.ndarray:
    """WAV 데이터를 별도 임시 파일 없이 16kHz 모노 float32 파형으로 변환합니다."""
    if content[:4] not in (b"RIFF", b"RF64") or content[8:12] != b"WAVE":
        raise HTTPException(status_code=400, detail="WAV 파일만 지원합니다.")

    # 헤더의 샘플레이트를 조작해 출력을 부풀리는 파일이 있어 출력 길이를 제한한다
    command = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-f", "wav", "-i", "pipe:0",
        "-t", str(MAX_AUDIO_SECONDS + 1),
        "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
    ]
    try:
        pcm = subprocess.run(
            command, input=content, capture_output=True, check=True, timeout=DECODE_TIMEOUT
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"[transcribe] 오디오 디코딩 실패: {e.stderr!r}")
        raise HTTPException(status_code=400, detail="WAV 파일을 읽을 수 없습니다.") from None

    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        raise HTTPException(status_code=400, detail="오디오 데이터가 비어 있습니다.")
    if audio.size > MAX_AUDIO_SECONDS * SAMPLE_RATE:
        raise HTTPException(status_code=413, detail=f"오디오는 최대 {MAX_AUDIO_SECONDS}초까지 지원합니다.")
    return audio


# ── 엔드포인트 ────────────────────────────────────────────────────────────────
@app.post("/transcribe", max_body_size=MAX_UPLOAD_MB * 1024 * 1024)
def transcribe(
    file: Annotated[UploadFile, File(description="변환할 WAV 파일")],
    language: str = LANGUAGE,
) -> JSONResponse:
    """
    WAV 파일을 받아 텍스트로 변환합니다.

    - **file**: WAV 형식 오디오 파일
    - **language**: 언어 코드 (기본값: ko). 쿼리 파라미터로 덮어쓸 수 있음.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="모델이 아직 로딩 중입니다. 잠시 후 재시도해 주세요.")

    if not (file.filename or "").lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="WAV 파일만 지원합니다.")

    language = language or LANGUAGE
    if language not in LANGUAGES:
        raise HTTPException(status_code=400, detail="지원하지 않는 언어 코드입니다.")

    with model_lock:
        start_time = time.perf_counter()
        audio = decode_wav(file.file.read())
        # task를 생략하면 기본 언어와 다른 language를 받을 때 whisperx가 ValueError를 낸다
        result = model.transcribe(audio, language=language, task="transcribe")
        elapsed = round(time.perf_counter() - start_time, 3)

    # 라이브러리 버전에 따라 늘어나는 필드는 빼고 기존 응답 형식을 유지한다
    segments = [
        {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
        for seg in result.get("segments", [])
    ]
    full_text = " ".join(seg["text"].strip() for seg in segments)

    return JSONResponse({
        "text":                full_text,
        "segments":            segments,
        "language":            result.get("language", language),
        "processing_time_sec": elapsed,
        "timestamp_kst":       datetime.now(KST).isoformat(),
        "model":               MODEL_SIZE,
        "device":              DEVICE,
    })


@app.get("/health")
async def health() -> dict[str, str | bool]:
    return {
        "status":  "ok",
        "model":   MODEL_SIZE,
        "device":  DEVICE,
        "loaded":  model is not None,
    }


# ── 실행 ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=PORT, reload=False)
