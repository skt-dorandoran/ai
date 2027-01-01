# T.mate AI (SKT FLY AI 8기 도란도란)

청각장애인을 위한 AI 음성 통화 앱 **T.mate**에서 쓸 음성 인식 모델을 학습하는 저장소입니다. 구음장애가 있는 사람의 한국어 말을 더 잘 받아쓰도록 [`openai/whisper-small`](https://huggingface.co/openai/whisper-small)을 파인튜닝합니다.

처음 보는 사람이 처음 보는 문장을 읽은 455조각에서 글자 오류율(CER)이 **12.49%에서 10.30%로** 내려갔습니다(둘 다 빔 5). 최종 시험이 아직 **진행 중**이라 신뢰구간은 없습니다.

음성, 전사문, 모델 가중치는 이 저장소에 없습니다.

## 전체 구성에서의 역할

| 저장소 | 역할 |
|---|---|
| [frontend](https://github.com/skt-dorandoran/frontend) | T.mate Android 앱 |
| [backend](https://github.com/skt-dorandoran/backend) | 실시간 STT, 음성 클론/TTS, 추천 답변과 발화 보정 API |
| ai (현재 저장소) | 발화 보정에 쓸 구음장애 음성 인식 모델의 학습과 평가 |

통화 중 AI 보정은 녹음한 말을 글로 바꾼 뒤 backend에서 문장을 다듬습니다. [기능 시연 영상의 AI 보정 장면](https://www.youtube.com/watch?v=IDYq5XzOaw8&t=144s)에서 "음성 분석 중..."이 나오는 부분이 글로 바꾸는 단계입니다.

### WhisperX 서버에서 바꾼 이유

이 저장소에는 원래 WhisperX로 WAV 파일을 받아쓰는 서버가 있었습니다.

- WhisperX는 Whisper로 받아쓰는 도구입니다. 구음장애 발음을 가르치려면 그 안의 Whisper 모델을 학습해야 합니다.
- 2코어 CPU에서는 가장 작은 `tiny`로도 4초짜리 음성에 4~7초가 걸렸습니다. 앱은 응답을 6초까지만 기다립니다.
- 앱에 [휴대폰 안에서 받아쓰는 기능](https://github.com/skt-dorandoran/frontend/pull/73)이 들어가서, 서버 없이 쓸 수 있는 작은 모델이 필요해졌습니다.

예전 서버 코드와 문서는 [커밋 `f073bb5`](https://github.com/skt-dorandoran/ai/tree/f073bb5)에서 볼 수 있습니다.

## 결과 요약

시험: 학습에 없는 화자 16명이 학습에 없는 문장을 읽은 455조각

| 모델 | CER, 빔 5 | CER, 빔 없음 |
|---|---|---|
| 원래 `whisper-small` | 12.49% | 14.05% |
| 파인튜닝한 모델 | **10.30%** | **11.05%** |

![학습 스텝별 글자 오류율](docs/learning-curve.svg)

- 디코더를 얼리고 인코더만 2,400스텝 학습한 뒤, 인코더를 학습한 것 0.875와 원래 것 0.125로 섞었습니다.
- 학습, 섞는 비율 고르기, 위의 시험은 MacBook(M2, 16GB)에서 했습니다.
- 자세한 수치는 [결과](docs/results.md)와 [`results/`](results)에 있습니다.

## 폴더 구조

```
core/       글 정리(common), 채점(score), 묶음 읽기와 섞기 계획(packs), 강제 정렬(align)
prepare/    원본 정리, 문장 자르기, 화자 기준 분할, 묶기
train/      학습(train), 쉬는 시간에만 돌리는 실행기(idle), 규칙(rules.json)
evaluate/   인코더·디코더 섞기와 받아쓰기(decode), 신뢰구간(compare)
mobile/     앱용 ONNX 변환, int8 양자화, 정확도 측정
tests/      데이터 없이 도는 단위 시험
results/    집계한 수치(CSV, JSON)
docs/       과정, 결과, 결론과 한계, 오류율 정의
work/       음성, 목록, 모델, 조각별 결과. 커밋되지 않음
```

## 실행 방법

ffmpeg가 필요합니다. 아래 명령은 모두 저장소 최상위 폴더에서 실행합니다. 작업 폴더를 바꾸려면 환경변수 `STT_WORK`에 경로를 지정하세요.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-prepare.txt     # 학습과 채점만 할 때는 requirements.txt
hf download openai/whisper-small --revision 973afd24965f72e36ca33b3055d56a652f456b4d --local-dir work/base
```

### 1. 데이터 준비

[AI 허브](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=608)에서 직접 신청해 승인받아야 합니다. 저희가 나눠 드릴 수 없습니다. AI 허브는 해외 서버나 클라우드에 올리는 것을 국외 반출로 보고 별도 합의를 요구합니다. 옮기기 전에 이용정책을 확인하세요.

`<원본>` 폴더에는 `label_data/<장애 종류>/*.json`과 `voice_data/<장애 종류>/*.wav`가 있어야 합니다.

```bash
python prepare/labels.py <원본>        # 정답 목록
python prepare/to_flac.py <원본>       # 16kHz 모노 FLAC
python prepare/segment.py              # 정답과 맞춰 자르기. 40분마다 멈추므로 끝날 때까지 되풀이
python prepare/clean_text.py           # 더듬거나 고쳐 말한 글 정리
python prepare/split.py                # 화자 기준 분할
python prepare/check_split.py          # 겹침 검사, 처음 보는 문장 표시
python prepare/drop_double.py --write  # 두 번 읽었는데 글은 한 번인 조각 빼기
python prepare/make_lists.py           # 학습, dev, dev2 등 최종 목록
for name in test test2 general dev own; do python prepare/pack.py $name; done
```

### 2. 학습

```bash
python train/train.py --run frozen --arm frozen --micro 1 --trim --max-steps 900
python train/train.py --run slow --arm slow --micro 1 --trim --max-steps 900
python train/train.py --choose frozen slow
python train/train.py --run @chosen --arm @chosen --micro 1 --trim
```

같은 명령을 다시 실행하면 저장한 곳에서 이어집니다. `python train/idle.py train/jobs.json`은 네 단계를 맥이 쉴 때만 차례로 돌립니다. 디스크 여유가 11GB보다 적으면 저장하지 않고 멈춥니다.

### 3. 섞기와 채점

```bash
M=work/best/frozen/step_002400
python evaluate/decode.py --tuned $M --mix 0.5,0.5 0.875,0.125 1,0 --pack dev --part dev
python evaluate/decode.py --tuned $M --mix 0.5,0.5 0.875,0.125 1,0 --pack dev --part dev2
python evaluate/decode.py --tuned $M --mix 0.875,0.125 0,0 --decode beam5 greedy --batch 4 --pack test --sentence unseen
python evaluate/compare.py unseen 원래=work/results/test_unseen_e0000_d0000_beam5.jsonl 새모델=work/results/test_unseen_e0875_d0125_beam5.jsonl
python evaluate/decode.py --tuned $M --mix 0.875,0.125 --save work/mixed
```

### 4. 앱용 변환

앱과 같은 sherpa-onnx 1.12.24에 맞춘 코드입니다. 학습과 다른 환경(Python 3.9, torch 2.8.0, openai-whisper 20250625, transformers 4.57.6, onnx 1.19.1, onnxruntime 1.19.2, soundfile)이 필요합니다.

```bash
python mobile/convert.py --hf work/mixed --exporter <sherpa-onnx>/scripts/whisper/export-onnx.py --out work/mobile
python mobile/quantize.py work/mobile
python mobile/bytetokens.py work/mobile
python mobile/eval.py --run <run.c를 빌드한 파일> --models work/mobile --enc encoder.int8pc --dec decoder.int8allpc --pack dev --part dev
```

이 버전은 빔 서치를 지원하지 않아 앱에서는 빔 없는 수치를 기대해야 합니다. 이번에 학습한 모델은 아직 변환하지 않았습니다.

### 테스트

```bash
python -m unittest discover tests
```

## 문서

- [과정](docs/process.md): 데이터 정리와 분할, 학습 규칙, 단계별 결과, 문제와 해결
- [결과](docs/results.md)
- [결론과 한계](docs/conclusion.md)
- [오류율 정의](docs/metrics.md)

## 한계

- 최종 시험이 끝나지 않았습니다. 신뢰구간을 구하기 전이라 개선이 통계적으로 뚜렷한지는 아직 말할 수 없습니다.
- 처음 보는 문장은 사실상 대본 하나이고, 정답과 잘 맞는 조각만 골라 실제 통화보다 쉽습니다.
- 시험용 455조각은 앞선 모델을 비교할 때도 쓴 적이 있습니다.
- 의료용이 아닙니다. 진단이나 치료 판단에 쓰지 마세요.

나머지는 [결론과 한계](docs/conclusion.md)에 있습니다.

## 데이터 출처

이 연구는 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 "구음장애 음성인식 데이터"를 활용하여 수행된 연구입니다. 본 연구에 활용된 데이터는 [AI 허브(aihub.or.kr)](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=608)에서 다운로드할 수 있습니다. 이 데이터는 한국지능정보사회진흥원의 사업결과입니다.

함께 학습한 일반 한국어 음성

| 자료 | 이용허락 |
|---|---|
| [Zeroth-Korean](https://www.openslr.org/40/) | CC BY 4.0 |
| [FLEURS ko_kr](https://huggingface.co/datasets/google/fleurs) | CC BY 4.0 |
| [Simple Voice Questions ko_kr](https://huggingface.co/datasets/google/mseb_svq) | CC BY 4.0 |

모델과 도구: [openai/whisper-small](https://huggingface.co/openai/whisper-small)(Apache-2.0), [kresnik/wav2vec2-large-xlsr-korean](https://huggingface.co/kresnik/wav2vec2-large-xlsr-korean)(Apache-2.0, 문장 자르기), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)(Apache-2.0). 가중치를 섞는 방법은 [WiSE-FT](https://arxiv.org/abs/2109.01903)를 참고했습니다.

## 역할 분담

| 이름 | 내용 |
|---|---|
| 윤수용 ([Richardyun01](https://github.com/Richardyun01)) | WhisperX 서버 초기 구현, 설치 및 실행 문서 작성 |
| 한재용 ([rigizer](https://github.com/rigizer)) | 저장소 생성, PR 병합, WhisperX 서버의 Docker 구성, 라이브러리 갱신, 보안 및 오류 수정, 문서 정비, Whisper 파인튜닝 |

## 라이선스

코드와 문서는 [MIT License](LICENSE)입니다. 학습 데이터와 모델 가중치에는 적용되지 않습니다. 구음장애 음성은 [AI 허브 이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)을, 일반 음성과 바탕 모델은 각각의 이용허락을 따릅니다.
