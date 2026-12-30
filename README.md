# T.mate AI 서버 (SKT FLY AI 8기 도란도란)

청각장애인을 위한 AI 음성 통화 앱 **T.mate**의 음성 인식(STT) 서버입니다. WAV 파일을 받아 [WhisperX](https://github.com/m-bain/whisperX)로 텍스트를 뽑아 줍니다. 코드는 `whisperx_server` 폴더에 있습니다.

## 전체 구성에서의 역할

| 저장소 | 역할 |
|---|---|
| [frontend](https://github.com/skt-dorandoran/frontend) | T.mate Android 앱 |
| [backend](https://github.com/skt-dorandoran/backend) | 실시간 STT(Deepgram), 음성 클론/TTS(ElevenLabs), 추천 답변과 발화 보정(OpenAI) API |
| ai (현재 저장소) | WhisperX 기반 파일 단위 STT |

통화 중 AI 보정 화면에서 "보정 시작"을 눌렀을 때의 동작 순서

1. 앱이 녹음한 WAV 파일을 이 서버의 `POST /transcribe`로 전송
2. 응답으로 받은 `text`를 앱이 백엔드의 `/api/v1/ai/correct-speech`로 보내 문장 보정
3. 이 서버의 응답이 없거나 비어 있으면 실시간 자막 텍스트로 보정 요청

[기능 시연 영상의 AI 보정 장면](https://www.youtube.com/watch?v=IDYq5XzOaw8&t=144s)에서 "음성 분석 중..."이 나올 때 이 과정이 진행됩니다.

백엔드는 이 서버를 호출하지 않고 앱이 직접 호출합니다. 앱에서 쓰는 주소는 frontend의 `NetworkUrlUtil.kt`에 있는 `WHISPER_X_HTTP_BASE_URL`입니다.

## 기능

- WAV 파일의 음성을 텍스트와 구간별 시간으로 변환 (기본 한국어, 요청마다 언어 변경 가능)
- NVIDIA GPU가 있으면 CUDA(float16), 없으면 CPU(int8)로 자동 실행
- 업로드 크기, WAV 형식, 오디오 길이, 언어 코드 검증
- 변환은 한 번에 한 요청씩 처리 (변환 중에도 상태 확인 API는 응답)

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

로그에 `[startup] 모델 로딩 완료`가 나오면 `http://localhost:8000`으로 요청할 수 있습니다.

- 처음 실행할 때 모델(`large-v2`는 약 3GB)을 받아 `models` 볼륨에 보관
- 종료: `docker compose down`
- CPU에서 `large-v2`는 매우 느리고 메모리도 많이 사용. CPU로 확인할 때는 `.env`의 `MODEL_SIZE`를 `tiny`나 `base`로 변경

앱과 연동할 때는 GPU를 권장합니다. 앱은 응답을 6초까지만 기다리는데, 2코어 CPU에서는 `tiny`로도 4초짜리 음성 변환에 4~7초가 걸렸습니다.

NVIDIA GPU를 쓰려면 드라이버와 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)을 설치하고 아래처럼 실행합니다. (x86_64 전용)

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

### 로컬 실행

Python 3.13, ffmpeg 필요. Windows, macOS 설치 방법은 [whisperx_server/README.md](whisperx_server/README.md) 참고.

## 환경변수

`whisperx_server/.env`에 작성하고, 비워 두면 기본값을 사용합니다. `.env`는 커밋 금지.

| 이름 | 기본값 | 설명 |
|---|---|---|
| `MODEL_SIZE` | `large-v2` | Whisper 모델. `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3` 등. 클수록 정확하지만 느리고 메모리를 많이 사용 |
| `LANGUAGE` | `ko` | 요청에 `language`가 없을 때 사용할 언어 코드. 지원하지 않는 값이면 서버 시작 실패 |
| `PORT` | `8000` | 서버에 접속할 때 사용할 포트 |
| `MAX_UPLOAD_MB` | `25` | 업로드 요청의 최대 크기(MB) |
| `MAX_AUDIO_SECONDS` | `600` | 오디오 최대 길이(초) |
| `HF_TOKEN` | 없음 | Hugging Face 토큰(선택). **비밀 값, 유출 금지** |

`HF_TOKEN`은 없어도 됩니다. 모델을 받다가 요청 제한에 걸릴 때만 발급하세요.

1. [Hugging Face](https://huggingface.co/join)에 가입 후 로그인
2. [Settings > Access Tokens](https://huggingface.co/settings/tokens)에서 `Read` 권한으로 토큰 생성
3. `.env`의 `HF_TOKEN`에 입력

## API

서버 실행 후 `http://localhost:8000/docs`에서도 확인할 수 있습니다.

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

음성이 없는 파일이면 `text`는 빈 문자열, `segments`는 빈 배열로 응답합니다.

| 상태 코드 | 원인 |
|---|---|
| 400 | WAV 파일이 아니거나 읽을 수 없음, 오디오가 비어 있음, 지원하지 않는 언어 코드 |
| 413 | 업로드 크기 또는 오디오 길이 초과 |
| 422 | `file` 누락 |

## 보안 참고

- 인증 기능이 없으니 인터넷에 직접 공개하지 말고 신뢰할 수 있는 네트워크에서만 사용하세요.
- CORS 미허용. 다른 출처의 웹 페이지에서는 응답을 읽을 수 없음 (Android 앱은 영향 없음)
- 라이브러리(pyannote.audio, Hugging Face Hub)의 사용 통계 전송은 꺼 둠
- WhisperX가 `torch 2.8`과 `huggingface-hub 1.0 미만`(그에 따라 `transformers 4`)만 지원해서, 상위 버전에서만 수정된 두 라이브러리의 취약점이 남아 있습니다. 주로 신뢰할 수 없는 모델 파일을 불러올 때 생기는 문제라 `MODEL_SIZE`에 출처가 불분명한 모델은 지정하지 마세요.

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

`requirements.in`을 수정하고 [uv](https://docs.astral.sh/uv/)로 고정 파일을 다시 만듭니다. GPU용은 아래 명령에서 `cpu`를 `cu128`로, 출력 파일을 `requirements-gpu.txt`로 바꿔 한 번 더 실행하세요.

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

모의 모델로 API의 정상, 오류 응답을 확인합니다. 모델은 받지 않아도 되고, 로컬 실행 환경이 필요합니다.

```bash
cd whisperx_server
pip install -r requirements-dev.txt
python -m pytest tests
```

## 역할 분담

| 이름 | 내용 |
|---|---|
| 윤수용 ([Richardyun01](https://github.com/Richardyun01)) | WhisperX 서버 초기 구현, 설치 및 실행 문서 작성 |
| 한재용 ([rigizer](https://github.com/rigizer)) | 저장소 생성, PR 병합, Docker 구성, 라이브러리 갱신, 보안 및 오류 수정, 문서 정비 |

## 라이선스

[MIT License](LICENSE)
