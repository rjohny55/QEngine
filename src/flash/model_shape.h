#pragma once

namespace flash_shape {

#ifdef QE_QWEN4_35B
constexpr bool qwen4 = true;
constexpr int hidden = 2048, layers = 40, experts = 256, topk = 8, intermediate = 512;
constexpr int query_heads = 16, value_heads = 32, hc_low_rank = 256;
constexpr int ngram_rows = 1250028, native_context = 1048576;
#else
constexpr bool qwen4 = false;
constexpr int hidden = 2560, layers = 48, experts = 512, topk = 10, intermediate = 640;
constexpr int query_heads = 24, value_heads = 48, hc_low_rank = 320;
constexpr int ngram_rows = 2500012, native_context = 262144;
#endif

constexpr int hc_streams = 4;
constexpr int ple_layer = 1, ngram_heads = 16, ngram_dim = hidden / ngram_heads;

}  // namespace flash_shape
