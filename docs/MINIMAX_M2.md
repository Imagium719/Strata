# MiniMax M2.7 on Windows and Linux with NVIDIA GPUs

This fork adds a text model to Strata. Use the source checkout for the
engine, Terminal, server and desktop host. The upstream installers and model
catalog have their own list of supported models. No weights are included here.

[Windows 中文使用说明](MINIMAX_M2_WINDOWS.zh-CN.md)

## Choose a model

* For **Unsloth MiniMax-M2.7 UD-Q4_K_M**, put every GGUF shard in one
  directory. Select the directory or any shard. The Terminal uses the
  embedded tokenizer and chat template. The tested set takes 130.54 GiB
  on disk. Check available RAM as well as VRAM before loading.
* A **mixed-width RP bundle** has a `model.json`, one `.m2rp` weight
  file, a matching expert order, `tokenizer.json` and `chat_template.jinja`.
  Select the directory or its `.m2rp` file. The manifest supplies `name`,
  `model`, `file_bytes`, `order` and `context`. These bundles contain experts
  with different widths and quantization formats. A regular GGUF needs no
  conversion to a bundle.

Both paths expect the 62-layer M2.7 architecture with 3,072 hidden channels,
Q8_0 embeddings and attention weights, and a Q6_K output. The original
router chooses eight of 256 experts in each layer. The weight reader checks
the shapes and formats. Other M2 variants or quantizations may fail these
checks. The engine does not train, quantize or prune the model on startup.

## Build from the repository root

Use a C++20 compiler, CMake, Ninja, CUDA and Python. Choose one numeric
CUDA architecture matching **all** selected cards. For example, use 75
for a 2080 Ti or 86 for a 3080. The option is off in the ordinary builds.

### Windows x64

Use the x64 Native Tools Command Prompt for Visual Studio 2022 with the CUDA
Toolkit on PATH. The example uses CUDA 12.9 and SM89. Change 89 to match
the compute capability reported by `nvidia-smi`, without the decimal point.

```bat
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r terminal/requirements-build.txt -r terminal/requirements.txt
cmake -S engine -B engine/build/m27 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_MINIMAX_M2=ON -DSTRATA_BUILD_TESTS=ON
cmake --build engine/build/m27 --target strata-minimax-m2 -j 4
set "MODEL=D:\Models\mindOpen60"
python terminal/strata.py minimax-m2 --model-path "%MODEL%" --gpu 0 --context 8192 --tier B --plan
```

Read the RAM check at the end of the plan, even if the command returned
zero. Start with the same options and remove `--plan` to serve locally.
Windows uses the smaller of available RAM and commit capacity. On WDDM
the planner also checks local VRAM pressure, including desktop clients when
adapter counters are available. Multi-GPU runs check the tightest shared
segment budget when DXGI reports one. If it is too small, try `--tier auto`
with the model on a local SSD.

The MiniMax Windows CUDA workflow builds for one architecture at a time.
Its hosted runner checks compilation, package dependencies, startup and CPU
paths only. Testing actual inference requires a Windows PC with a matching GPU.
For a prebuilt engine, extract all files from the matching package into
`engine/build/m27/src/minimax_m2` and install the Python runtime dependencies.
Keep the DLLs beside `strata-minimax-m2.exe`.

### Linux

```sh
python -m pip install -r terminal/requirements.txt
cmake -S engine -B engine/build/m27 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSTRATA_BUILD_MINIMAX_M2=ON -DSTRATA_BUILD_TESTS=ON
cmake --build engine/build/m27 --target strata-minimax-m2 -j 4
```

The Terminal looks for
`engine/build/m27/src/minimax_m2/strata-minimax-m2`. To use a different
file, pass `--engine-path FILE` to `launch` or `--exe FILE` to `minimax-m2`.
The CMake install component is `minimax_m2`.

## Check the fit and start a server

Replace the example path and GPU numbers. Use `--gpu 0` for a single card.
Numbers follow PCI bus order. The engine visits cards in the order you list.

```sh
MODEL=/path/to/MiniMax-M2.7-GGUF/UD-Q4_K_M
python terminal/strata.py minimax-m2 --model-path "$MODEL" --gpu 0,1 \
  --context 8192 --tier B --plan
```

This runs the engine's planner. Look at the layers, expert slots and
MiB left on each card and the RAM needed for the remaining weights. If
tier B will not fit, try a smaller file, more cards or tier C. The
separate `launch --plan` previews setup and downloads.

```sh
python terminal/strata.py launch --family minimax-m2 --model-path "$MODEL" \
  --gpu 0,1 --context 8192 --tier B --thinking off \
  --set decode-graph=on --set prefill-pipe=auto \
  --save-preset m27 --port 8095 --yes --no-tui
curl http://127.0.0.1:8095/v1/models
```

Use the model id returned above in your chat client. The OpenAI base URL
is `http://127.0.0.1:8095/v1`. For SillyTavern select a chat completions
connection. Send messages and let the server apply the model's template.
`--thinking off` starts replies with an empty reasoning span. With thinking
on, leave output room for both reasoning and the answer.

Set `--thinking on` for a default of `high`. A request can override this
with `reasoning_effort` on Chat Completions or `reasoning.effort` on
Responses. The MiniMax template has a thinking switch. Strata implements
the levels by limiting how long the model can think before it answers.

| Request level | Thinking budget in tokens |
| --- | ---: |
| `none` or `off` | Thinking disabled |
| `minimal` | 1,024 |
| `low` | 2,048 |
| `medium` | 4,096 |
| `high` | 8,192 |
| `xhigh` or `max` | 16,384 |

The model can finish thinking earlier. The total output limit includes
both reasoning and the final answer. Strata can shorten the budget to
leave room for the answer. Set `reasoning_budget_tokens` to specify your
own budget. Zero removes the explicit limit. Use `reasoning_effort: "none"`
to disable thinking for one request.

```sh
python terminal/strata.py launch --status
python terminal/strata.py launch --stop --preset m27
```

The source desktop host accepts a local model through the Models screen.
Select GPUs, context, KV format, CPU assistance and a RAM limit there.
A managed download needs an explicit, trusted HTTPS URL ending in
`/model.json` with the bundle files in the same directory. Supply it as
`--model-path` to `launch`. SHA-256 entries for the model and assets are
required for a download. They check the files against that manifest.
Verify the publisher yourself. No program from a bundle is installed.

## Tune for this computer

The best worker count depends on memory bandwidth and how many cores the
process can use. The PCIe link and expert hit rate also affect the choice.
Keep the same card order, CPU affinity, RAM budget and context when measuring
and serving. Stop other heavy work. A sweep can reload the whole model
several times. Ordinary launches skip this step.

* **Quick tune** is available through `launch --tune quick` and the desktop
  **Tune model** action. Use `--tune thorough` for more trials. Add
  `--tune-allow-small` to try placements that can change rounding and replies.
  A thorough run can try leaving another core free. Use `--retune` after
  changing the hardware or the workload. A start can use a saved tuning
  without measuring again.
* **Engine calibration** tests the PCIe share, CPU worker count, adaptive
  expert exchanges and prompt pipeline when applicable. With all experts in
  VRAM there are no CPU misses to tune. Use the commands below for a separate
  profile with an explicit review and rollback. The two tuners are alternative
  workflows. The runtime can also adjust the CPU share as it measures each
  stage during decode.

For a quick comparison with CPU assistance, add
`--set cpu-experts=auto --set pcie-frac=auto --tune quick --tune-allow-small`
to the launch above. The engine sizes its worker pool at startup. On Linux
it considers the process's CPU affinity. For a wider search over worker
counts, use engine calibration with `--cpu-experts auto`. It tries the
live pool size and smaller counts. Extra counts can come from the number
of performance cores or the cores per socket. Review a report on the same
CPU set that measured it. Changing the set invalidates the report.

```sh
python terminal/strata.py minimax-m2 --model-path "$MODEL" --gpu 0,1 \
  --tier B --context 8192 --decode-graph --prefill-pipe auto \
  --cpu-experts auto --pcie-frac auto --cpu-prefill 1 --print-config > m27.json
python terminal/strata.py tune auto m27.json --plan
python terminal/strata.py engine calibrate --profile m27.json --plan
python terminal/strata.py engine calibrate --profile m27.json \
  --measure --exclusive --out m27-result.json
python terminal/strata.py engine calibrate --profile m27.json --review-result m27-result.json
```

Use `--exclusive` only with the selected devices free. If you want to use
the reviewed result, apply it to this profile and serve it directly.

```sh
python terminal/strata.py engine calibrate --profile m27.json \
  --apply-result m27-result.json --exclusive
python terminal/serve/server.py --engine strata --config m27.json --host 127.0.0.1 --port 8095
```

Stop the server before running
`python terminal/strata.py engine calibrate --profile m27.json --rollback-result m27-result.json --exclusive`.
Keep the report, application record and profile together. Recheck the
result on your own conversations. Short tuning prompts can miss different
experts from a long role-play history.

## Controls

The option names below belong to `python terminal/strata.py minimax-m2`.
With `launch` use the corresponding launch flags or `--set name=value` for
engine options. Run `minimax-m2 --help` for accepted values. Without
`--plan` or `--print-config` this command serves on loopback in the
foreground until you stop it.

| Goal | Settings |
| --- | --- |
| Keep all experts in VRAM | `--tier A` requires full residency. `--decode-graph` can then run the routed experts without reading the IDs back at every layer. |
| Use system memory | `--tier B` keeps the cold weights in pinned RAM. Allow for buffers, KV, the OS and other programs. `--ram-budget-mib` caps model RAM in the planner. |
| Allow file reads | `--tier auto` or `--tier C` can leave cold experts in the model files. `--host-expert-mib` limits pinned expert storage. `--file-prefetch K` uses router lookahead. Small random reads on a network drive can be slow. |
| Share VRAM | `--vram-mib` caps each card. `--vram-reserve-mib` leaves extra room. `--vram-elastic` can release and restore cache segments between requests using `/v1/vram` on cards with CUDA virtual memory support. |
| Use several GPUs | Contiguous layer ranges are balanced by size. `--prefill-pipe auto` schedules prompt chunks. A single decode token visits the cards in sequence. To use the last card as a helper, try `--peer-device 1` with two cards. `--expert-cache-device1 auto` and the other numbered options assign helper caches by position in the list. |
| Control prefill | `--prefill-batch 1024` is the default chunk limit. `--prefill-batch auto:4096` can borrow expert slots for a larger prompt and then return them. |
| Compute some misses on CPU | The Terminal leaves this off unless requested. `--cpu-experts auto --pcie-frac auto` uses Strata's pool planner and measured transfer rates. `--cpu-prefill 1` also admits one-row prompt experts. `--pool-cores`, `--host-core`, `--pool-affinity` and `--aux-cpus` control thread placement. |
| Control the split | `--pcie-frac 0` sends eligible misses to CPU. `1` streams them to the GPU. The intermediate values budget bytes per layer. Experts stay whole. `--cpu-expert-kib` caps the size of one CPU job. |
| Learn a cache order | `--expert-profile-save FILE` records usage. `--expert-profile FILE` loads a matching profile. `--fixed-expert-cache` stops exchanges. `--adapt-every`, `--adapt-swaps` and `--adapt-decay` adjust the policy. |
| Save KV space | `--kv q8_0` is the default. Alternatives are `f16`, `k8v4` and `q4_0`. `--kv-resident TOKENS` streams whole KV layers from RAM. Each concurrent slot needs its own KV. |
| Switch conversations | `--conversation-cache-mib N` parks histories in RAM. `--slot-save-path DIR` enables disk save and restore through `/slots/0` with one active slot. Use a private directory. |
| Serve more requests | `--parallel 2` through `8` enables concurrent decode. The server supports streaming, cancellation, tools, logit bias and log probabilities. |
| Copy repeated text | `--suffix-draft 4 --lookup-max-t 6` proposes continuations from token history. The model verifies them. Gains depend on repetition. |
| Sample on the GPU | `--gpu-sampler` uses Strata's CUDA sampling chain with a top-k limit of 64. Its random sequence can differ from CPU sampling. |

## Limits and interpretation

This is a Windows and Linux CUDA shape engine for text. It shares Strata's cache,
worker pool, native kernels, server, Terminal and tuning infrastructure.
The MiniMax forward pass handles attention, routing and groups of different
expert widths. Some fused paths are specific to SM75. There is no tensor
parallelism, image input, MTP head or external draft model in this port.

`--skip-tau`, `--turbo-ssd` and route tail skipping can omit expert work
and change the answer. They are off by default. Even with no skipping,
CPU and GPU kernels can round differently. Cache movement and the length
of a reused prompt prefix can then affect greedy output. To compare
implementations, hold the prefix, weights, cache placement and tokens fixed.

With `--log FILE`, `decode_misses` includes CPU jobs, `decode_cpu` counts
CPU jobs and `decode_bytes` counts streamed weights. A cache hit rate counts
routed experts. It does not account for differences in their sizes.
The last sampled token has no KV until it is fed back to the engine.

## Check the build

```sh
python -m pytest -q terminal/serve/test_minimax_m2.py \
  terminal/tests/terminal/test_minimax_launch.py terminal/tests/tuning/test_minimax.py
cmake --build engine/build/m27 --target src/minimax_m2/all -j 4
ctest --test-dir engine/build/m27 -R '^mm2_' --output-on-failure
```

Set `-DSTRATA_M2_TEST_GGUF=/path/to/first-shard.gguf` when configuring CMake
to compare the dense projections with a real checkpoint. Most other tests
use generated inputs. Some need two CUDA devices. The separate
`strata-minimax-m2-probe` target provides offline replay and slot checks.
