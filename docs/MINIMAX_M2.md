# MiniMax M2.7 on this branch

This branch adds a Linux CUDA engine for local MiniMax M2.7 text chat. It uses a
prebuilt RP bundle, one active conversation at a time, and enough system RAM
for every expert that does not fit on the GPUs. The weights stay in GPU or
pinned host memory after loading. There is no disk tier during generation.

The command below runs from a source checkout. The upstream installers, model
catalog and automatic downloads still cover their original models.

## Build

Use a C++20 compiler, CMake, Ninja, the CUDA toolkit and the Terminal's Python
dependencies. Set one CUDA architecture matching all selected GPUs. The local
test setup uses SM75 cards.

```sh
python -m pip install -r terminal/requirements.txt
cmake -S engine -B engine/build/m27 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSTRATA_BUILD_MINIMAX_M2=ON -DSTRATA_BUILD_TESTS=ON
cmake --build engine/build/m27 --target strata-minimax-m2 -j 4
```

The feature is off by default. The Terminal looks for
`engine/build/m27/src/minimax_m2/strata-minimax-m2`. Pass `--exe PATH` to use
another build. The installer component is `minimax_m2`.

## Check memory and start

Set `MODEL` to a directory containing a matching `model.json`, `.m2rp` weight
file, expert priority file, `tokenizer.json` and `chat_template.jinja`. The
manifest supplies `name`, `model`, `file_bytes`, `order` and `context`. The
Terminal uses its own engine and server code. It never starts scripts or
programs from the bundle by default. Use trusted weight files. The size check
does not authenticate a bundle.

```sh
MODEL=/path/to/mindOpen60
python terminal/strata.py minimax-m2 --model-path "$MODEL" --gpu 0,1 --plan
python terminal/strata.py minimax-m2 --model-path "$MODEL" --gpu 0,1 --port 8095
```

GPU indices follow PCI order. Use `--gpu 0` for one card. Read the planner's
available RAM check before starting. It includes loading buffers and headroom.
Use `--context 8192` to set the total token budget and `--prefill-batch 1024`
to choose a prompt chunk size. `--vram-mib` sets a planning cap per GPU.
`--thinking off` starts replies with an empty reasoning span. With thinking on,
allow enough output tokens for the reasoning and the answer.

The server listens on loopback. Stop with Ctrl+C. Pass `--log FILE` to keep
the engine's placement, transfer and timing counters.

```sh
curl http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimax-m2.7-rp-mindOpen60","messages":[{"role":"user","content":"Write two lines of dialogue."}],"reasoning_effort":"none","temperature":0,"max_tokens":128}'
```

Use `--print-config` to get a JSON configuration for the standard
`python terminal/serve/server.py --engine strata --config FILE` entry point.
The profile enables adaptive expert placement, byte-balanced layer splitting,
8-bit KV, split decode attention and the fast prompt kernels. The initial
expert order must match the model. Promotions exchange whole experts within
a layer and layout group. The engine does not change their precision or width
during generation.

## Try CUDA graphs during decode

Add `--decode-graph` to the Terminal command to try this path. It is off by
default. The first generation records the operations for each layer. Short
and long attention use separate graphs, so the first token crossing the
attention threshold can take longer too. Prompt processing is unchanged.

The GPU starts work on resident experts while the host arranges transfers
for the missing ones. Each transfer can overlap other experts. The engine
still waits for the route and joins all outputs before the next layer.
The graph reads the current token position and expert placement on every
replay. The option works with the CPU workers below. Route statistics
use the ordinary path. On SM75, supported combinations of IQ2_XXS,
IQ3_XXS and K quants can share two kernels across widths. Other layouts
use the existing kernels for each group.

## Try CPU experts during decode

With `STRATA_NATIVE_EXPERTS=ON`, use `--cpu-experts` to choose how many
workers help the host thread during decode. The host also computes rows.
It uses the physical core set aside by the Strata pool when available,
then restores its original CPU affinity before the next prompt.
For example, try seven workers and cap CPU work at 67% of the weight
bytes missing from each layer.

```sh
python terminal/strata.py minimax-m2 --model-path "$MODEL" --gpu 0,1 \
  --cpu-experts 7 --cpu-expert-pct 67 --decode-graph --log m2-cpu.log
```

Experts stay whole. The engine visits them in pack order and sends each
missing expert to the CPU if it fits the remaining budget. With a cap below
100%, a single miss still streams to the GPU. Optionally add
`--cpu-expert-kib 1024` to keep individual CPU jobs at or below 1 MiB.
Without either cap, workers handle all misses. Omit `--cpu-experts` and
both caps to keep the original GPU path. Prompt processing is unchanged.

Workers read pinned RAM while the GPU runs its experts. The GPU combines
all results in router order. CPU activation quantization and rounding can
change the generated text. Compare speed and replies on your own prompts.
In the log, `decode_misses` includes CPU jobs. `decode_cpu` counts those
jobs when nonzero. `decode_bytes` counts streamed weights, `decode_swaps`
counts bytes promoted to the GPU and `decode_cpu_result_bytes` counts
CPU results copied to the GPU.

With adaptive placement, an expert can move from CPU to GPU between two
requests. The different rounding can then change the reply even at
temperature zero. For comparisons, add `--fixed-expert-cache` to keep
the calibrated starting placement. This leaves prompt KV reuse enabled.
The speed and hit rate can change. For a GPU-only reference, omit the CPU
options.

### A local decode comparison

These are paired measurements on two 22 GiB RTX 2080 Ti cards, with
mindOpen60 (59.99 GiB), 8K context and INT8 KV. The host had two Xeon
E5-2698 v3 CPUs and one 16 GiB DDR4-2133 module per socket. The main
thread and 15 workers ran on one socket. Each step replayed the same
token history and expert placement, rotating the run order. The test
covered 704 decode positions across 20 role-play prompts. It excluded
loading, prefill, warm-up and cache replacement.

| Decode path | Ordinary, tokens/s | With `--decode-graph`, tokens/s |
| --- | ---: | ---: |
| GPU only | 22.91 | 24.28 |
| `--cpu-experts 15 --cpu-expert-pct 75` | 24.32 | 25.66 |

For each row, enabling graphs preserved every logit in the comparison.
The two rows can produce different logits. The CPU cap applies to each
layer. Streamed weights fell from 269.35 to 155.35 MiB per token on
average. These timings are for this machine and set of prompts.

In a separate run with graphs enabled throughout, caps of 67% and 75%
gave 25.28 and 25.24 tokens/s. Sending every miss to the CPU gave 24.50
tokens/s. It took 61.85 ms at the 95th percentile, compared with 53.91 ms
at 67%. The GPU-only result for that run was 24.21 tokens/s.

## Integration and limits

* `engine/src/minimax_m2` links the Strata engine, including the variable-size
  ExpertCache, and reuses the Ling router and Hy4 expert heat tracker. The
  MiniMax forward pass handles its own attention, per-layer expert groups and
  transfers. The SM75 IQ kernel specialization is private to this target.
* `terminal/serve/server.py` owns HTTP, streaming, the queue, tokenization,
  chat templates, cancellation and request statistics. The engine uses the
  same line protocol and input reader as Ling. It reuses the latest KV prefix.
  An identical retry can reuse the entire prompt, including its original logits
  before sampling penalties. A different preceding conversation can change the
  prefix length and prompt chunk boundaries. With the fast kernels, even greedy
  answers can vary across those layouts. Match the prefix for comparisons.
  Decode cache lookups count routed experts for tokens actually fed back into
  the model. The last emitted token has no KV until the next forward pass.
* This profile supports text conversations. Tool calling, images, logprobs,
  logit bias, speculative decoding and continuous batching are unavailable.
  The launcher expects the RP bundle. Raw GGUF experiments still use the
  engine directly. A GeForce card of another generation needs its own build.

### Which Strata features work with this model?

For the Linux CUDA path, use the following limits when planning a run. The
[engine reference](DETAILS.md) describes options across several model families.
Each shape engine implements its own subset.

| Area | Available here | Still missing for MiniMax |
| --- | --- | --- |
| Expert placement | Calibrated initial slots, optional adaptive exchanges, concurrent transfers and GPU work | [Helper GPU caches and peer execution](SECOND_GPU.md) |
| CPU work | Strata's CPU expert pool during decode, with manual size and percentage limits | CPU prefill sharing and automatic CPU versus PCIe tuning |
| System RAM | Pinned memory for every expert outside the GPU cache | The [Linux file tier](DETAILS.md#linux-file-tier) and its prefetch path |
| Context | INT8 KV on the GPUs, reuse of the latest matching prefix | 4-bit KV, mixed K8/V4, host KV streaming, [parking conversations](DETAILS.md#conversation-cache) and restoring session files |
| Multiple GPUs | [Contiguous layer ranges](MULTI_GPU.md) and pipelined prompt chunks | Per-stage tuning from measured PCIe speeds and automatic pipeline chunk sizing |
| Serving | Text streaming, cancellation, queueing and sampling controls | Concurrent decode slots, prompt lookup drafting and tool calls |
| Setup | Source build and the `minimax-m2` command with a local bundle | Desktop catalog, managed downloads and the standard `strata launch` flow |

A queued request waits for the active one. Switching conversations can cost
a new prefill. With a single request, different GPUs can process different
prompt chunks at once. Each decode token visits the GPUs in layer order.

For calibration work, build the separate `strata-minimax-m2-probe` target.
Its `--study` mode enables layer replacement in memory for local sensitivity
experiments. The serving target leaves those commands disabled.

## Tests

```sh
python -m pytest -q terminal/serve/test_minimax_m2.py
cmake --build engine/build/m27 --target src/minimax_m2/all -j 4
ctest --test-dir engine/build/m27 -R '^mm2_' --output-on-failure
```

The dense projection test is optional. Configure with
`-DSTRATA_M2_TEST_GGUF=/path/to/first-shard.gguf` for the complete
UD-Q4_K_M shard set. Other tests use synthetic data.
