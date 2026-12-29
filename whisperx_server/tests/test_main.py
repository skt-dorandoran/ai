"""실제 모델 대신 모의 모델로 API의 정상, 오류 응답을 확인한다. (ffmpeg 필요)"""

import io
import struct
import sys
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main  # noqa: E402


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language, task):
        self.calls.append((audio, language, task))
        return {
            "segments": [
                {"text": " 안녕하세요", "start": 0.0, "end": 0.5, "avg_logprob": -0.1},
                {"text": " 반갑습니다", "start": 0.5, "end": 1.0, "avg_logprob": -0.2},
            ],
            "language": language,
        }


@pytest.fixture
def fake_model():
    return FakeModel()


@pytest.fixture
def client(monkeypatch, fake_model):
    monkeypatch.setattr(main.whisperx, "load_model", lambda *args, **kwargs: fake_model)
    with TestClient(main.app) as test_client:
        yield test_client


def make_wav(seconds=1.0, rate=16000, channels=1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(b"\x00\x01" * int(seconds * rate) * channels)
    return buffer.getvalue()


def post(client, content, name="audio.wav", **params):
    return client.post("/transcribe", files={"file": (name, content, "audio/wav")}, params=params)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "model": main.MODEL_SIZE, "device": main.DEVICE, "loaded": True,
    }


def test_transcribe_response_format(client):
    response = post(client, make_wav())
    body = response.json()
    assert response.status_code == 200
    assert set(body) == {
        "text", "segments", "language", "processing_time_sec", "timestamp_kst", "model", "device",
    }
    assert body["text"] == "안녕하세요 반갑습니다"
    assert body["segments"][0] == {"start": 0.0, "end": 0.5, "text": " 안녕하세요"}
    assert body["language"] == main.LANGUAGE


@pytest.mark.parametrize(("rate", "channels"), [(8000, 1), (16000, 1), (44100, 2)])
def test_audio_is_resampled_to_16k_mono(client, fake_model, rate, channels):
    assert post(client, make_wav(1.0, rate, channels)).status_code == 200
    audio, _, _ = fake_model.calls[0]
    assert audio.ndim == 1
    assert audio.size == pytest.approx(16000, abs=50)


@pytest.mark.parametrize(("language", "expected"), [("en", "en"), ("", main.LANGUAGE)])
def test_language_parameter(client, fake_model, language, expected):
    assert post(client, make_wav(), language=language).status_code == 200
    assert fake_model.calls[0][1:] == (expected, "transcribe")


@pytest.mark.parametrize(
    ("content", "name"),
    [
        (make_wav(), "audio.mp3"),
        (b"", "audio.wav"),
        (b"not a wav file", "audio.wav"),
        (b"RIFF\x00\x00\x00\x00WAVE", "audio.wav"),
        (make_wav(0), "audio.wav"),
    ],
)
def test_invalid_file_is_rejected(client, fake_model, content, name):
    response = post(client, content, name)
    assert response.status_code == 400
    assert "ffmpeg" not in response.text
    assert fake_model.calls == []


def test_unknown_language_is_rejected(client):
    assert post(client, make_wav(), language="xx").status_code == 400


def test_missing_file_is_rejected(client):
    assert client.post("/transcribe").status_code == 422


def test_too_large_upload_is_rejected(client, fake_model):
    response = post(client, b"\x00" * (main.MAX_UPLOAD_MB * 1024 * 1024 + 1))
    assert response.status_code == 413
    assert fake_model.calls == []


def test_too_long_audio_is_rejected(client, fake_model):
    # 샘플레이트를 낮게 조작하면 작은 파일도 매우 긴 오디오가 된다
    content = bytearray(make_wav(1.0))
    struct.pack_into("<II", content, 24, 10, 20)
    assert post(client, bytes(content)).status_code == 413
    assert fake_model.calls == []
