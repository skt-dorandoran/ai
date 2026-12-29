# WhisperX STT Server 로컬 실행

Docker 없이 직접 실행하는 방법입니다. 전체 설명, API, 환경변수는 [상위 README](../README.md)를 참고하세요. 명령은 모두 `whisperx_server` 폴더에서 실행합니다.

## 1. ffmpeg 설치 (필수)

없으면 서버가 시작되지 않습니다.

```bash
# Windows (PowerShell, 비관리자). 설치 후 터미널을 다시 시작합니다.
winget install ffmpeg

# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg
```

`ffmpeg -version`으로 설치를 확인합니다.

## 2. Python 3.13 가상환경

```bash
# Windows
py -3.13 -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3.13 -m venv .venv
source .venv/bin/activate
```

WhisperX가 Python 3.14 이상을 지원하지 않으므로 3.13을 사용합니다. macOS는 Apple Silicon, macOS 14 이상이 필요합니다.

## 3. 라이브러리 설치

PyTorch를 포함한 모든 버전이 파일에 고정되어 있어 따로 설치할 것이 없습니다. `--no-deps`를 반드시 붙입니다.

```bash
# CPU
pip install --no-deps -r requirements.txt

# NVIDIA GPU (Windows / Linux x86_64, CUDA 12.8)
pip install --no-deps -r requirements-gpu.txt
```

`nvidia-smi`에 표시되는 CUDA 버전이 12.8 이상이면 GPU용을 사용할 수 있습니다. CUDA 라이브러리는 함께 설치됩니다.

## 4. 실행

```bash
# 필요하면 .env.example을 .env로 복사해 값을 수정합니다.
python main.py
```

서버가 뜨면 아래 로그가 출력됩니다.

```
[startup] 모델 로딩: large-v2 / device=cuda / compute=float16
[startup] 모델 로딩 완료
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

시작할 때 `torchcodec is not installed correctly` 경고가 나올 수 있습니다. 이 서버는 torchcodec으로 파일을 읽지 않으므로 동작에 영향이 없습니다.

## 같은 네트워크의 다른 기기에서 호출

`<노트북_IP>`는 서버를 실행하는 컴퓨터의 로컬 IP입니다. (Windows는 `ipconfig`, macOS는 `ipconfig getifaddr en0`으로 확인)

```python
import requests

with open("audio.wav", "rb") as f:
    response = requests.post(
        "http://<노트북_IP>:8000/transcribe",
        files={"file": ("audio.wav", f, "audio/wav")},
    )

print(response.json()["text"])
```
