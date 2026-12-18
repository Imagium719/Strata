#pragma once

namespace mm2 {
constexpr int Hidden = 3072, Head = 128, Q = 6144, KV = 1024, Ffn = 1536, Layers = 62;
constexpr int Experts = 256, Top = 8, Vocab = 200064, Context = 4096;
constexpr int MaxBatch = 8192;
constexpr int ShortContext = 8192, ChatLimit = 65536;
constexpr int AttentionParts = 64, AttentionScratch = AttentionParts * (Q / Head) * (Head + 2);
} // namespace mm2
