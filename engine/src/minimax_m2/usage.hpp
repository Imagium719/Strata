#pragma once
#include <string_view>

namespace mm2 {
// The Terminal reads an indented option per line to discover the engine's flags.
constexpr std::string_view Usage = R"(strata-minimax-m2 --serve --model MODEL [options]
strata-minimax-m2 MODEL --plan | --chat | --study | N_NEW [options]

Choose a MiniMax M2.7 .m2rp file or the first UD-Q4_K_M GGUF shard.
The Terminal's minimax-m2 command sets the tokenizer and model defaults.

  --serve
  --model FILE
  --plan
  --chat
  --context 256..65536
  --parallel 1..8
  --kv f16|fp16|q8_0|int8|q4_0|k8v4
  --kv8
  --kv-resident TOKENS
  --batch 1..8192
  --prefill-batch N|auto[:N]
  --prefill N|auto[:N]
  --prefill-pipe auto|COST
  --decode-graph
  --split-decode
  --fast-attention
  --fast-experts
  --fast-projections
  --gpu-sampler
  --suffix-draft N
  --lookup-max-t N
  --tier auto|A|B|C
  --vram-mib N
  --vram-reserve-mib N
  --vram-elastic
  --vram-segment-mib N
  --ram-budget-mib N
  --host-expert-mib N
  --file-prefetch N
  --balance-layers
  --cache-order FILE
  --adaptive
  --adapt-async 0|1
  --adapt-every N
  --adapt-swaps N
  --adapt-decay FACTOR
  --adapt-min-gain FACTOR
  --rp-cache
  --expert-profile FILE
  --expert-profile-save FILE
  --expert-profile-save-every MINUTES
  --skip-tau FRACTION
  --turbo-ssd
  --turbo-ssd-threshold N
  --expert-cache-device1 N|auto (also devices 2..5)
  --expert-cache-remote-placement stripe|layer
  --remote-expert-opt
  --peer-device N
  --peer-reserve-mib N
  --peer-slots N
  --peer-prefill-rows N
  --peer-adapt-swaps N
  --conversation-cache-mib N
  --conversation-cache-slots N
  --conversation-cache-min-tokens N
  --conversation-cache-min-free-mib N
  --conversation-cache-rewind-keep N
  --session-files
  --input IDS.txt
  --compare
  --route-stats NEW.csv
  --study
  --kv-pool N
  --study-lanes N
  --capture-context N
  --capture-pipeline
  --tensor-map FILE
)"
#ifdef STRATA_NATIVE_EXPERTS
R"(  --cpu-experts WORKERS|auto
  --pool-workers WORKERS|auto
  --pool-cores LIST
  --pool-affinity all|auto|p-cores|measure
  --pool-tasks N
  --host-core first|last|sibling
  --no-host-worker
  --aux-cpus off|auto|LIST
  --pcie-frac FRACTION|auto
  --cpu-prefill 1..8
  --cpu-expert-kib N
  --cpu-expert-pct PERCENT
)"
#endif
#ifdef MM2_EXPERT_OFFSETS
"  --expert-offsets FILE\n"
#endif
#ifdef MM2_CALIBRATION
"  --replay\n  --check-slots N\n"
#endif
;
} // namespace mm2
