// Runs NemoChonk Nano on iansltx's engine and keeps the best logits of every row.
//
// Links the engine's own library (scripts/oracle/build-nemo-logits.sh), as neither upstream nor
// its M1 fork has this model or a teacher-logits tool for it. One row a step after the prefill,
// without the Neural Engine, so that every row's logits are the GPU's alone.
//
// Usage: nemo-logits METALLIB GGUF JOBS_JSON OUT_FOLDER
//
// JOBS_JSON: {"context": N, "top": K, "jobs": [{"name", "prompt": [ids], and either
// "generate": N (greedy, up to the end token) or "forced": [ids]; "repeat": true to run it
// twice and compare every logit}]}. Writes OUT_FOLDER/<name>.json for each job: the tokens and,
// for the row before each of them, its logit, rank, negative log likelihood and the top K.

#include "metal/MetalBackend.hpp"
#include "model/NemoChonk.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::model;

namespace {

constexpr uint32_t kEndToken = 2;

struct Run final {
  std::vector<uint32_t> tokens;
  NSMutableArray *rows = [NSMutableArray array];
  std::vector<uint64_t> digests;
  double prefillSeconds = 0.0, decodeSeconds = 0.0, decodeGpuSeconds = 0.0;
};

std::vector<uint32_t> readTokens(NSArray *array) {
  std::vector<uint32_t> out;
  out.reserve(array.count);
  for (NSNumber *id in array) {
    if (id.unsignedIntValue >= NemoChonkModel::vocabulary) throw std::runtime_error("token out of range");
    out.push_back(id.unsignedIntValue);
  }
  return out;
}

// FNV-1a over the bits of a row.
uint64_t digestOf(std::span<const float> logits) {
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (float value : logits) hash = (hash ^ std::bit_cast<uint32_t>(value)) * 0x100000001b3ULL;
  return hash;
}

NSDictionary *rowOf(std::span<const float> logits, uint32_t target, size_t top) {
  std::vector<uint32_t> order(logits.size());
  std::iota(order.begin(), order.end(), 0u);
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top), order.end(),
                    [&](uint32_t a, uint32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });
  const double best = logits[order[0]];
  double sum = 0.0;
  uint32_t rank = 0;
  for (float value : logits) {
    if (!std::isfinite(value)) throw std::runtime_error("a row holds non-finite logits");
    sum += std::exp(double(value) - best);
    rank += value > logits[target];
  }
  NSMutableArray *pairs = [NSMutableArray arrayWithCapacity:top];
  for (size_t i = 0; i < top; ++i) [pairs addObject:@[ @(order[i]), @(logits[order[i]]) ]];
  return @{
    @"target": @(target),
    @"target_logit": @(logits[target]),
    @"rank": @(rank),
    @"nll": @(best + std::log(sum) - double(logits[target])),
    @"top": pairs,
  };
}

// The prompt, then a row for each token: the forced ones, or up to `generate` greedy ones.
Run runJob(NemoChonkModel &model, std::span<const uint32_t> prompt, std::span<const uint32_t> forced,
           uint32_t generate, size_t top) {
  Run run;
  model.reset();
  run.prefillSeconds = model.prefill(prompt).wallSeconds;
  const size_t count = forced.empty() ? generate : forced.size();
  while (run.tokens.size() < count) {
    @autoreleasepool {
      const auto logits = model.logits();
      const uint32_t token = forced.empty() ? model.argmaxToken() : forced[run.tokens.size()];
      if (token >= model.vocabulary) throw std::runtime_error("no best token");
      [run.rows addObject:rowOf(logits, token, top)];
      run.digests.push_back(digestOf(logits));
      run.tokens.push_back(token);
      if (run.tokens.size() == count || (forced.empty() && token == kEndToken)) break;
      const auto step = model.decode(token);
      run.decodeSeconds += step.wallSeconds;
      run.decodeGpuSeconds += step.gpuSeconds;
    }
  }
  return run;
}

void runAll(NemoChonkModel &model, NSDictionary *input, NSString *folder) {
  const size_t top = [input[@"top"] unsignedIntegerValue];
  if (!top || top > NemoChonkModel::vocabulary) throw std::runtime_error("top is out of range");
  for (NSDictionary *job in input[@"jobs"]) {
    @autoreleasepool {
      NSString *name = job[@"name"];
      const auto prompt = readTokens(job[@"prompt"]);
      const auto forced = readTokens(job[@"forced"] ?: @[]);
      const uint32_t generate = [job[@"generate"] unsignedIntValue];
      if (prompt.empty() || (forced.empty() == !generate))
        throw std::runtime_error("a job needs a prompt and either generate or forced");
      const Run run = runJob(model, prompt, forced, generate, top);
      NSMutableDictionary *out = [@{
        @"name": name,
        @"tokens": [NSMutableArray array],
        @"rows_data": run.rows,
        @"prefill_s": @(run.prefillSeconds),
        @"decode_s": @(run.decodeSeconds),
        @"decode_gpu_s": @(run.decodeGpuSeconds),
        @"chunk_rows": @(model.options().maxChunkRows),
      } mutableCopy];
      for (uint32_t token : run.tokens) [out[@"tokens"] addObject:@(token)];
      if ([job[@"repeat"] boolValue])
        out[@"repeats"] = @(runJob(model, prompt, run.tokens, 0, top).digests == run.digests);
      NSError *error = nil;
      NSData *data = [NSJSONSerialization dataWithJSONObject:out options:0 error:&error];
      NSString *path = [folder stringByAppendingPathComponent:[name stringByAppendingPathExtension:@"json"]];
      if (!data || ![data writeToFile:path options:NSDataWritingAtomic error:&error])
        throw std::runtime_error(std::string("cannot write a result: ") + error.localizedDescription.UTF8String);
      std::printf("%s: prompt %zu, tokens %zu, prefill %.2f s, decode %.2f tok/s%s\n", name.UTF8String,
                  prompt.size(), run.tokens.size(), run.prefillSeconds,
                  double(run.tokens.size() - 1) / std::max(run.decodeSeconds, 1e-9),
                  !out[@"repeats"] ? "" : [out[@"repeats"] boolValue] ? ", repeats" : ", DOES NOT REPEAT");
      std::fflush(stdout);
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 5) {
      std::fprintf(stderr, "usage: %s METALLIB GGUF JOBS_JSON OUT_FOLDER\n", argv[0]);
      return 2;
    }
    try {
      NSData *data = [NSData dataWithContentsOfFile:@(argv[3])];
      NSDictionary *input = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
      if (![input isKindOfClass:NSDictionary.class]) throw std::runtime_error("cannot read the jobs");
      NemoChonkOptions options =
          NemoChonkModel::optionsForServing([input[@"context"] unsignedIntValue], /*aneEnabled=*/false);
      options.aneMixer = false;
      options.aneFfn = false;
      metal::MetalBackend backend{std::string(argv[1])};
      NemoChonkModel model(backend, argv[2], options);
      runAll(model, input, @(argv[4]));
      return 0;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "nemo-logits: %s\n", error.what());
      return 1;
    }
  }
}
