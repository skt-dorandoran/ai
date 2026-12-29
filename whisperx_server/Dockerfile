FROM python:3.13-slim

# CPU: requirements.txt / GPU: requirements-gpu.txt
ARG REQUIREMENTS=requirements.txt

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/huggingface \
    TORCH_HOME=/models/torch \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements*.txt ./
# 전체 의존성이 버전까지 고정되어 있으므로 --no-deps로 목록에 있는 것만 설치한다
RUN pip install --no-cache-dir --no-deps -r ${REQUIREMENTS}

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /models \
    && chown app:app /models

COPY main.py ./

USER app
VOLUME /models
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
