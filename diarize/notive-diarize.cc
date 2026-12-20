// 축어록 화자 분리 실행 파일. sherpa-onnx C API를 감싼다.
// 음성(16kHz mono 16bit PCM)은 표준 입력으로만 받고 파일에 쓰지 않는다.
// 사용: notive-diarize <분리 모델> <목소리 모델> <스레드 수> <화자 수>
// 출력: "p <처리> <전체>"(진행), "s <시작ms> <끝ms> <화자번호>"(구간), 마지막에 "done".
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "sherpa-onnx/c-api/c-api.h"

static int32_t Progress(int32_t done, int32_t total, void *) {
  std::printf("p %d %d\n", done, total);
  std::fflush(stdout);
  return 0;
}

int main(int argc, char **argv) {
  if (argc != 5) return 2;
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
#endif
  std::vector<float> samples;
  std::vector<int16_t> buffer(1 << 16);
  size_t read = 0;
  while ((read = std::fread(buffer.data(), sizeof(int16_t), buffer.size(), stdin)) > 0) {
    for (size_t i = 0; i != read; ++i) samples.push_back(buffer[i] / 32768.0f);
    if (samples.size() > 16000u * 60 * 60 * 3) return 3;  // 앱의 상한 3시간
  }
  if (samples.empty()) return 3;

  const int32_t threads = std::atoi(argv[3]);
  SherpaOnnxOfflineSpeakerDiarizationConfig config;
  std::memset(&config, 0, sizeof(config));
  config.segmentation.pyannote.model = argv[1];
  config.segmentation.num_threads = threads;
  config.segmentation.provider = "cpu";
  config.embedding.model = argv[2];
  config.embedding.num_threads = threads;
  config.embedding.provider = "cpu";
  config.clustering.num_clusters = std::atoi(argv[4]);
  // 평가(stt-model-selection-20261207)와 같은 값.
  config.min_duration_on = 0.3f;
  config.min_duration_off = 0.5f;

  const SherpaOnnxOfflineSpeakerDiarization *sd = SherpaOnnxCreateOfflineSpeakerDiarization(&config);
  if (!sd) return 4;
  const SherpaOnnxOfflineSpeakerDiarizationResult *result = SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
      sd, samples.data(), static_cast<int32_t>(samples.size()), Progress, nullptr);
  if (!result) return 5;
  const int32_t count = SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result);
  const SherpaOnnxOfflineSpeakerDiarizationSegment *segments = SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result);
  for (int32_t i = 0; i != count; ++i) {
    std::printf("s %d %d %d\n", static_cast<int>(segments[i].start * 1000), static_cast<int>(segments[i].end * 1000), segments[i].speaker);
  }
  std::printf("done\n");
  SherpaOnnxOfflineSpeakerDiarizationDestroySegment(segments);
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(result);
  SherpaOnnxDestroyOfflineSpeakerDiarization(sd);
  return 0;
}
