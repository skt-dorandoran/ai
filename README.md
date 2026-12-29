# T.mate AI 서버 (SKT FLY AI 8기 도란도란)

청각장애인을 위한 AI 음성 통화 앱 **T.mate**의 음성 인식(STT) 서버입니다. WAV 파일을 받아 [WhisperX](https://github.com/m-bain/whisperX)로 텍스트로 변환하는 FastAPI 서버이며, 코드는 `whisperx_server` 폴더에 있습니다.

## 전체 구성에서의 역할

| 저장소 | 역할 |
|---|---|
| [frontend](https://github.com/skt-dorandoran/frontend) | T.mate Android 앱 |
| [backend](https://github.com/skt-dorandoran/backend) | 실시간 STT(Deepgram), 음성 클론/TTS(ElevenLabs), 추천 답변과 발화 보정(OpenAI) API |
| ai (현재 저장소) | WhisperX 기반 파일 단위 STT |

통화 중 AI 보정 화면에서 "보정 시작"을 누르면 다음 순서로 동작합니다.

1. 앱이 녹음한 WAV 파일을 이 서버의 `POST /transcribe`로 직접 보냅니다.
2. 앱이 받은 `text`를 백엔드의 `/api/v1/ai/correct-speech`로 보내 문장을 보정합니다.
3. 이 서버의 응답이 없거나 비어 있으면 앱은 기존 실시간 자막 텍스트로 보정을 요청합니다.

[기능 시연 영상의 AI 보정 장면](https://www.youtube.com/watch?v=IDYq5XzOaw8&t=144s)(2026년 2월 버전)에서 "음성 분석 중..."이 표시되는 동안이 이 과정에 해당합니다.

백엔드는 이 서버를 호출하지 않습니다. 앱에서 사용하는 주소는 frontend의 `NetworkUrlUtil.kt`에 있는 `WHISPER_X_HTTP_BASE_URL`입니다.

## 기능

- WAV 파일의 음성을 텍스트와 구간별 시간으로 변환 (기본 한국어, 요청마다 언어 변경 가능)
- NVIDIA GPU가 있으면 CUDA(float16), 없으면 CPU(int8)로 자동 실행
- 업로드 크기, WAV 형식, 오디오 길이, 언어 코드 검증
- 한 번에 한 요청씩 변환하며, 변환 중에도 상태 확인 API는 응답

## 폴더 구조

```
whisperx_server/
├── main.py                    # FastAPI 서버
├── tests/test_main.py         # 모의 모델을 사용하는 API 테스트
├── Dockerfile
├── docker-compose.yml         # 기본 구성 (CPU)
├── docker-compose.gpu.yml     # NVIDIA GPU 추가 설정
├── .env.example               # 환경변수 예시
├── requirements.in            # 직접 사용하는 라이브러리
├── requirements-overrides.txt # 플랫폼별 예외
├── requirements.txt           # CPU용 전체 고정 버전
├── requirements-gpu.txt       # CUDA 12.8용 전체 고정 버전
└── requirements-dev.txt       # 테스트용
```

## 실행 방법

### Docker (권장)

```bash
cd whisperx_server
cp .env.example .env
docker compose up -d --build
docker compose logs -f
```

`[startup] 모델 로딩 완료`가 출력되면 `http://localhost:8000`으로 요청할 수 있습니다. 처음 실행할 때 모델(`large-v2`는 약 3GB)을 내려받아 `models` 볼륨에 보관합니다. 종료는 `docker compose down`입니다.

CPU에서 `large-v2`는 매우 느리고 메모리를 많이 사용하므로, CPU로 동작을 확인할 때는 `.env`에서 `MODEL_SIZE`를 `tiny`나 `base`로 낮추세요. 앱은 응답을 6초까지만 기다리는데, 2코어 CPU에서는 `tiny`로 4초 분량의 음성을 변환하는 데에도 4~7초가 걸렸습니다. 앱과 연동할 때는 GPU를 권장합니다.

NVIDIA GPU를 사용하려면 드라이버와 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)을 설치한 뒤 GPU 설정을 함께 지정합니다. (x86_64 전용)

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

### 로컬 실행

Python 3.13과 ffmpeg이 필요합니다. Windows, macOS 설치 방법은 [whisperx_server/README.md](whisperx_server/README.md)를 참고하세요.

## 환경변수

`whisperx_server/.env`에 작성합니다. 비워 두면 기본값을 사용하며, `.env`는 커밋하지 않습니다.

| 이름 | 기본값 | 설명 |
|---|---|---|
| `MODEL_SIZE` | `large-v2` | Whisper 모델. `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3` 등. 클수록 정확하지만 느리고 메모리를 많이 사용합니다. |
| `LANGUAGE` | `ko` | 요청에 `language`가 없을 때 사용할 언어 코드. 지원하지 않는 값이면 서버가 시작되지 않습니다. |
| `PORT` | `8000` | 서버에 접속할 때 사용할 포트 |
| `MAX_UPLOAD_MB` | `25` | 업로드 요청의 최대 크기(MB) |
| `MAX_AUDIO_SECONDS` | `600` | 오디오 최대 길이(초) |
| `HF_TOKEN` | 없음 | Hugging Face 토큰(선택). **비밀 값이므로 유출되어서는 안 됩니다.** |

`HF_TOKEN`은 없어도 동작합니다. 모델을 내려받을 때 요청 제한에 걸리는 경우에만 다음과 같이 발급합니다.

1. [Hugging Face](https://huggingface.co/join)에 가입하고 로그인합니다.
2. [Settings > Access Tokens](https://huggingface.co/settings/tokens)에서 `Read` 권한의 토큰을 만듭니다.
3. 생성된 값을 `.env`의 `HF_TOKEN`에 넣습니다.

그 외 항목은 발급이 필요 없습니다.

## API

서버를 실행한 뒤 `http://localhost:8000/docs`에서도 확인할 수 있습니다.

### `GET /health`

```json
{"status": "ok", "model": "large-v2", "device": "cuda", "loaded": true}
```

### `POST /transcribe`

| 위치 | 이름 | 필수 | 설명 |
|---|---|---|---|
| multipart/form-data | `file` | O | 확장자가 `.wav`인 WAV 파일 |
| 쿼리 | `language` | | 언어 코드 (예: `ko`, `en`). 기본값은 `LANGUAGE` |

```bash
curl -X POST "http://localhost:8000/transcribe?language=ko" -F "file=@sample.wav"
```

```json
{
  "text": "안녕하세요 반갑습니다",
  "segments": [
    {"start": 0.0, "end": 2.3, "text": " 안녕하세요 반갑습니다"}
  ],
  "language": "ko",
  "processing_time_sec": 1.234,
  "timestamp_kst": "2026-02-18T15:30:00.000000+09:00",
  "model": "large-v2",
  "device": "cuda"
}
```

음성이 없는 파일은 `text`가 빈 문자열, `segments`가 빈 배열입니다.

| 상태 코드 | 원인 |
|---|---|
| 400 | WAV 파일이 아니거나 읽을 수 없음, 오디오가 비어 있음, 지원하지 않는 언어 코드 |
| 413 | 업로드 크기 또는 오디오 길이 초과 |
| 422 | `file` 누락 |

## 보안 참고

- 인증 기능이 없으므로 인터넷에 직접 공개하지 말고 신뢰할 수 있는 네트워크에서만 사용합니다.
- CORS를 허용하지 않아 다른 출처의 웹 페이지에서는 응답을 읽을 수 없습니다. Android 앱은 영향을 받지 않습니다.
- 라이브러리(pyannote.audio, Hugging Face Hub)의 사용 통계 전송은 꺼져 있습니다.
- WhisperX가 `torch 2.8`과 `huggingface-hub 1.0 미만`(그에 따라 `transformers 4`)만 지원하여, 두 라이브러리에는 상위 버전에서만 수정된 취약점이 남아 있습니다. 주로 신뢰할 수 없는 모델 파일을 불러올 때의 문제이므로 `MODEL_SIZE`에 출처가 불분명한 모델을 지정하지 마세요.

## 주요 라이브러리

| 라이브러리 | 버전 | 용도 |
|---|---|---|
| Python | 3.13 | WhisperX가 지원하는 가장 높은 버전 |
| FastAPI / Uvicorn | 0.170.1 / 0.58.0 | API 서버 |
| WhisperX | 3.8.6 | 음성 구간 감지와 일괄 변환 |
| faster-whisper / CTranslate2 | 1.2.1 / 4.9.5 | Whisper 추론 |
| pyannote.audio | 4.1.1 | 음성 구간 감지(VAD) |
| PyTorch | 2.8.0 | VAD 추론, CUDA 감지 |
| ffmpeg | 배포판 기본 | WAV를 16kHz 모노로 변환 |

### 라이브러리 갱신

`requirements.in`을 수정하고 [uv](https://docs.astral.sh/uv/)로 고정 파일을 다시 만듭니다. GPU용은 `cpu`를 `cu128`로, 출력 파일을 `requirements-gpu.txt`로 바꿔 한 번 더 실행합니다.

```bash
cd whisperx_server
uv pip compile requirements.in --override requirements-overrides.txt \
  --universal --python-version 3.13 \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --no-annotate --emit-index-url \
  --custom-compile-command "README.md의 '라이브러리 갱신' 참고" \
  --upgrade -o requirements.txt
```

## 테스트

실제 모델을 내려받지 않고 API의 정상, 오류 응답을 확인합니다. 로컬 실행 환경에서 다음을 실행합니다.

```bash
cd whisperx_server
pip install -r requirements-dev.txt
python -m pytest tests
```

## 역할 분담

Git 이력으로 확인되는 내용입니다.

| 이름 | 내용 |
|---|---|
| 윤수용 ([Richardyun01](https://github.com/Richardyun01)) | WhisperX 서버 초기 구현, 설치 및 실행 문서 작성 |
| 한재용 ([rigizer](https://github.com/rigizer)) | 저장소 생성, PR 병합, Docker 구성, 라이브러리 갱신, 보안 및 오류 수정, 문서 정비 |

## 라이선스

[MIT License](LICENSE)
