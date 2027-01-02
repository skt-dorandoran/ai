# T.mate AI (SKT FLY AI 8기 도란도란)

청각장애인을 위한 AI 음성 통화 앱 **T.mate**에서 쓸 음성 인식 모델을 학습하는 저장소입니다. 청각장애로 발음이 불분명해진 말도 앱이 알아듣게 하려고 [`openai/whisper-small`](https://huggingface.co/openai/whisper-small)을 파인튜닝합니다. 학습에는 AI 허브 "구음장애 음성인식 데이터"를 썼고, 쓸 수 있는 녹음의 약 93%가 난청이 있는 사람의 음성입니다.

처음 보는 사람이 처음 보는 문장을 읽은 455조각에서 글자 오류율(CER)이 **12.49%에서 10.30%로** 내려갔습니다(둘 다 빔 5). 차이는 -2.19%p이고 95% 구간은 -3.60 ~ -1.05%p입니다.

학습한 모델(변환 전 가중치)은 [이 저장소의 릴리스](https://github.com/skt-dorandoran/ai/releases/tag/model-hearing-loss-whisper-small-v1)에서, 앱용으로 바꾼 모델은 [frontend 릴리스](https://github.com/skt-dorandoran/frontend/releases/tag/model-dysarthria-whisper-small-v1)에서 받을 수 있습니다. 음성과 전사문은 공개하지 않습니다.

## 전체 구성에서의 역할

| 저장소 | 역할 |
|---|---|
| [frontend](https://github.com/skt-dorandoran/frontend) | T.mate Android 앱 |
| [backend](https://github.com/skt-dorandoran/backend) | 추천 답변과 발화 보정 API |
| ai (현재 저장소) | 청각장애로 불분명해진 발음을 알아듣기 위한 음성 인식 모델의 학습과 평가 (발화 보정에 사용) |

통화 중 AI 보정은 녹음한 말을 글로 바꾼 뒤 backend에서 문장을 다듬습니다. [기능 시연 영상의 AI 보정 장면](https://www.youtube.com/watch?v=IDYq5XzOaw8&t=144s)에서 "음성 분석 중..."이 나오는 부분이 글로 바꾸는 단계입니다.

## 결과 요약

빔 5로 잰 글자 오류율입니다. 표의 위쪽 세 시험은 AI 허브 데이터에서 학습에 쓰지 않은 사람의 음성입니다. 대부분 난청이 있는 사람이지만 조음장애가 있는 사람도 있어, 청각장애인만의 결과는 아닙니다. 구간은 화자 단위 부트스트랩 95%입니다.

| 시험 | 조각 / 화자 | 원래 `whisper-small` | 파인튜닝한 모델 | 차이 |
|---|---|---|---|---|
| **처음 보는 문장 (주 비교)** | 455 / 16명 | 12.49% | **10.30%** | -2.19%p (-3.60 ~ -1.05) |
| 학습에서 뺀 다른 대본 | 301 / 14명 | 22.48% | **16.38%** | -6.11%p (-12.44 ~ -2.31) |
| 학습에 나온 문장 | 379 / 17명 | 20.49% | **11.92%** | -8.57%p (-16.97 ~ -3.62) |
| 일반 한국어 음성 | 75 / 45명 | 8.53% | **6.88%** | -1.65%p (-3.46 ~ -0.12) |

- 처음 보는 사람이 처음 보는 문장을 말해도 원래 모델보다 나아졌고, 일반 음성도 나빠지지 않았습니다.
- 빔 없이 재면 처음 보는 문장은 14.05%에서 11.05%입니다(-3.01%p, -4.73 ~ -1.71). 빔 서치만 써도 원래 모델이 좋아지므로 같은 방법끼리 비교해야 합니다.

![학습 스텝별 글자 오류율](docs/learning-curve.svg)

- 디코더를 얼리고 인코더만 2,400스텝 학습한 뒤, 인코더를 학습한 것 0.875와 원래 것 0.125로 섞었습니다.
- 학습, 섞는 비율 고르기, 위의 시험은 MacBook(M2, 16GB)에서 했습니다.
- 휴대폰용으로 줄인 모델(int8, 약 297MB, 빔 없음)은 처음 보는 문장에서 11.90%입니다. 줄이기 전보다 0.85%p 나쁩니다.
- 자세한 수치는 [결과](docs/results.md)와 [`results/`](results)에 있습니다.

## 학습 데이터

### 어떤 음성인가

AI 허브 "구음장애 음성인식 데이터" 가운데 **언어·청각장애가 있는 사람의 한국어 음성**입니다. 한 사람이 몇 분씩 길게 말한 녹음과 그 말을 적은 글이 짝을 이룹니다. 대부분 정해진 대본을 읽은 것이고, 자유롭게 말한 것으로 보이는 녹음도 일부 있습니다.

| 장애 종류 | 쓸 수 있는 녹음 | 학습 목록의 조각 |
|---|---|---|
| 전음성 난청 | 956개 | 20,676 |
| 감음신경성 난청 | 183개 | 4,016 |
| 조음장애 | 48개 | 2,135 |
| 발성장애 | 39개 | 1,797 |

녹음 1,226개 가운데 1,139개(약 93%)가 난청이 있는 사람의 음성이고, 나머지는 조음장애와 발성장애입니다. 같은 데이터의 뇌신경장애와 후두장애 음성은 쓰지 않았습니다.

### 받은 양과 실제로 쓴 양

| 단계 | 양 | 시간 | 화자 |
|---|---|---|---|
| 받은 녹음 | 1,282개 | | 183명 |
| 알아들을 수 없는 등급과 음성이 없는 것, 풀리지 않는 파일을 뺌 | 1,226개 | 173.9 | 177명 |
| 짧게 자름 | 58,567조각 | 159.3 | 177명 |
| 글과 잘 맞는 조각만 남김 | 41,362조각 | 111.5 | 174명 |
| 시험·검증용과 겹치는 문장 등을 뺀 학습 목록 | 28,624조각 | 76.7 | 143명 |
| **2,400스텝 동안 실제로 학습한 것** | **18,987조각** | **50.6** | **140명** |

화자 수는 데이터에 적힌 표기로 셌습니다. 같은 사람이 다르게 적혀 둘로 세어졌을 수 있습니다.

정리한 방법

- **자르기:** 글의 각 부분이 음성의 어디에 있는지 찾아 30초 이하로 잘랐습니다.
- **어긋난 조각 빼기:** 음성과 글이 잘 맞지 않는 조각은 뺐습니다.
- **더듬은 말 정리:** 더듬거나 고쳐 말한 부분을 글에서 지웠고, 어떻게 고칠지 확실하지 않은 조각은 뺐습니다.
- **두 번 읽은 조각 빼기:** 문장을 두 번 읽었는데 글에는 한 번만 남은 18조각을 학습에서 뺐습니다.
- **같은 문장 줄이기:** 여러 사람이 같은 대본을 읽어서, 한 에폭에 같은 문장은 2번까지만 나오게 했습니다.

### 학습, 검증, 시험

| 구분 | 조각 | 시간 | 화자 | 학습과 겹치는 화자 | 학습과 겹치는 문장 |
|---|---|---|---|---|---|
| 학습 목록 | 28,624 | 76.7 | 143명 | | |
| 검증 dev | 471 | 1.3 | 55명 | 48명 | 없음 |
| 검증 dev2 | 300 | 0.7 | 96명 | 95명 | 없음 |
| 시험, 처음 보는 문장 | 455 | 1.3 | 16명 | 없음 | 없음 |
| 시험, 학습에서 뺀 다른 대본 | 301 | 0.8 | 14명 | 없음 | 없음 |
| 시험, 학습에 나온 문장 | 379 | 1.0 | 17명 | 없음 | 있음(외운 정도를 보려고 고름) |

시험 화자는 학습과 검증 어디에도 나오지 않습니다. 검증은 문장만 처음 보는 것이고, 시험의 앞 두 가지는 사람과 문장이 모두 처음입니다. 다만 dev와 처음 보는 문장은 같은 대본이고, dev2와 다른 대본 시험도 같은 대본이라 글이 같은 조각이 많습니다.

### 함께 섞은 일반 한국어 음성

AI 허브 음성의 학습 목록에는 문장이 연 74,739개 있지만 서로 다른 것은 11,783개뿐입니다. 모델이 발음 대신 대본을 외우는 것을 줄이려고 일반 한국어 음성을 학습 예시의 40%로 섞었습니다.

| 자료 | 준비한 양 | 실제로 학습한 조각 |
|---|---|---|
| Zeroth-Korean | 22,068조각, 51.2시간 | 15,168 |
| Simple Voice Questions | 3,199조각, 4.4시간 | 3,199 |
| FLEURS | 2,304조각, 7.9시간 | 2,302 |
| 합 | 27,571조각, 63.5시간 | 20,669조각, 47.7시간 |

AI 허브 음성과 글은 이용 조건 때문에 이 저장소에 올리지 않으며, 저희가 나눠 드릴 수도 없습니다. 출처와 이용허락은 [데이터 출처](#데이터-출처)에, 자세한 과정은 [과정](docs/process.md)에 있습니다.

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

[AI 허브](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=608)에서 직접 신청해 승인받아야 합니다. AI 허브는 해외 서버나 클라우드에 올리는 것을 국외 반출로 보고 별도 합의를 요구합니다. 옮기기 전에 이용정책을 확인하세요.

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

이렇게 바꾼 모델은 [frontend 릴리스](https://github.com/skt-dorandoran/frontend/releases/tag/model-dysarthria-whisper-small-v1)에 있고, [앱을 빌드하면 함께 들어갑니다](https://github.com/skt-dorandoran/frontend/pull/81). 이 버전의 sherpa-onnx는 빔 서치를 지원하지 않아 빔 없이 씁니다.

| CER, 빔 없음 | 원래 `whisper-small` | 변환 전 | 앱 형식(int8) |
|---|---|---|---|
| dev 471조각 | 19.44% | 14.06% | 14.48% |
| 처음 보는 문장 455조각 | 14.05% | 11.05% | **11.90%** |

dev에서 0.5%p 넘게 나빠지지 않아야(14.56% 이하) 쓰기로 미리 정했고, 그 안에 들었습니다.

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

- 대본을 외운 효과가 일부 있습니다. 학습에 나온 문장에서 더 크게 좋아졌습니다.
- 처음 보는 문장은 사실상 대본 하나이고, 정답과 잘 맞는 조각만 골라 실제 통화보다 쉽습니다.
- 시험용 455조각은 앞선 모델을 비교할 때도 썼고, 섞는 비율의 후보도 그 결과를 보고 정했습니다.
- 청각장애가 있다고 모두 발음이 불분명한 것은 아닙니다. 난청이 각 화자의 발음에 얼마나 영향을 주었는지는 따로 확인하지 않았습니다.
- 시험에는 조음장애가 있는 사람도 들어 있고, 장애 종류별 결과는 여기에 싣지 않았습니다.
- 난수를 바꾼 반복 학습과 AI 허브 음성만 쓴 비교 학습은 하지 않았습니다.
- 앱 형식으로 바꾸면서 0.85%p 나빠졌습니다. int8로 줄인 탓인지 앱 실행기로 옮긴 탓인지 나눠 쟀지만, 어느 쪽인지 가리지 못했습니다.
- 갤럭시 S23 울트라에서 통화 중 받아쓰기가 동작했습니다. 6.9초 녹음에 1.07초, 9.4초 녹음에 1.39초가 걸렸습니다. 두 번뿐이라 참고값이고, 휴대폰에서의 정확도는 재지 않았습니다.
- 의료용이 아닙니다. 진단이나 치료 판단에 쓰지 마세요.

나머지는 [결론과 한계](docs/conclusion.md)에 있습니다.

## 데이터 출처

이 연구는 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 "구음장애 음성인식 데이터"를 활용하여 수행된 연구입니다. 본 연구에 활용된 데이터는 [AI 허브(aihub.or.kr)](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=608)에서 다운로드할 수 있습니다. 이 데이터는 한국지능정보사회진흥원의 사업결과입니다.

함께 학습한 일반 한국어 음성의 이용허락

| 자료 | 이용허락 |
|---|---|
| [Zeroth-Korean](https://www.openslr.org/40/) | CC BY 4.0 |
| [FLEURS ko_kr](https://huggingface.co/datasets/google/fleurs) | CC BY 4.0 |
| [Simple Voice Questions ko_kr](https://huggingface.co/datasets/google/mseb_svq) | CC BY 4.0 |

모델과 도구: [openai/whisper-small](https://huggingface.co/openai/whisper-small)(Apache-2.0), [kresnik/wav2vec2-large-xlsr-korean](https://huggingface.co/kresnik/wav2vec2-large-xlsr-korean)(Apache-2.0, 문장 자르기), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)(Apache-2.0). 가중치를 섞는 방법은 [WiSE-FT](https://arxiv.org/abs/2109.01903)를 참고했습니다.

## 역할 분담

| 이름 | 내용 |
|---|---|
| 윤수용 ([Richardyun01](https://github.com/Richardyun01)) | 초기 음성 인식 서버 구현, 설치 및 실행 문서 작성 |
| 한재용 ([rigizer](https://github.com/rigizer)) | 저장소 생성, PR 병합, 초기 서버의 Docker 구성, 라이브러리 갱신, 보안 및 오류 수정, 문서 정비, Whisper 파인튜닝 |

## 라이선스

코드와 문서는 [MIT License](LICENSE)입니다. 학습 데이터와 모델 가중치에는 적용되지 않습니다. AI 허브 음성은 [AI 허브 이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)을, 일반 음성과 바탕 모델은 각각의 이용허락을 따릅니다.
