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
