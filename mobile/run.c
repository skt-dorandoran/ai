// 앱과 같은 버전의 sherpa-onnx C API로 받아쓴다. 표준 입력: [샘플 수 int32][float32...]를 되풀이. 출력: 초<TAB>글
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "sherpa-onnx/c-api/c-api.h"
static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }
static double mb(void) {
  task_vm_info_data_t t; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&t, &n);
  return t.phys_footprint / 1e6;
}
int main(int c, char **v) {  // encoder decoder tokens tail_paddings threads
  SherpaOnnxOfflineRecognizerConfig k; memset(&k, 0, sizeof k);
  k.feat_config.sample_rate = 16000; k.feat_config.feature_dim = 80;
  k.model_config.whisper.encoder = v[1]; k.model_config.whisper.decoder = v[2]; k.model_config.tokens = v[3];
  k.model_config.whisper.language = "ko"; k.model_config.whisper.task = "transcribe";
  k.model_config.whisper.tail_paddings = atoi(v[4]); k.model_config.num_threads = atoi(v[5]);
  k.model_config.provider = "cpu"; k.model_config.model_type = "whisper"; k.decoding_method = "greedy_search";
  double t = now(), before = mb();
  const SherpaOnnxOfflineRecognizer *r = SherpaOnnxCreateOfflineRecognizer(&k);
  if (!r) return 1;
  fprintf(stderr, "sherpa-onnx %s 준비 %.2f초, 메모리 +%.0fMB\n", SherpaOnnxGetVersionStr(), now() - t, mb() - before);
  int n; double top = 0;
  while (fread(&n, 4, 1, stdin) == 1) {
    float *x = malloc(4L * n);
    if (fread(x, 4, n, stdin) != (size_t)n) return 2;
    t = now();
    const SherpaOnnxOfflineStream *s = SherpaOnnxCreateOfflineStream(r);
    SherpaOnnxAcceptWaveformOffline(s, 16000, x, n);
    SherpaOnnxDecodeOfflineStream(r, s);
    const SherpaOnnxOfflineRecognizerResult *o = SherpaOnnxGetOfflineStreamResult(s);
    printf("%.4f\t%s\n", now() - t, o && o->text ? o->text : ""); fflush(stdout);
    if (o) SherpaOnnxDestroyOfflineRecognizerResult(o);
    SherpaOnnxDestroyOfflineStream(s); free(x);
    if (mb() > top) top = mb();
  }
  fprintf(stderr, "받아쓰기 중 메모리 최대 +%.0fMB\n", top - before);
  return 0;
}
