# Crucible, two-GPU split fork

> **This is a fork.** It adds a two-GPU split to [Crucible](https://github.com/jaedync/crucible-strix-halo) `v0.62.0`: the integrated GPU of a Ryzen AI Max and a Radeon RX 7900 XTX over USB4 work on one model. I made it for Mistral 5 Nano and Swift 1.5 Flash-Next. It is unofficial, and the Crucible authors do not support it. I changed many files; [docs/SPLIT.md](docs/SPLIT.md#changes-to-crucible) says which. Everything below this block is the original README.

**Limits:** tested on one machine. Images only with Mistral 5 Nano. The install and update commands below fetch the original Crucible, without the split.

| Measured on Dec 28, 2026 (Ryzen AI Max+ 395, 128 GB, RX 7900 XTX over USB4) | Mistral 5 Nano | Swift 1.5 Flash-Next |
|---|---:|---:|
| One user, code, decode | 226 tok/s | 134 tok/s |
| Prompt of 16,384 tokens, engine only | 2.01 s | not measured |
| Prompt of 249,761 tokens, first token | 38.6 s | not measured |
| Eight users, all together, with their prompts | 290 to 292 tok/s | 127 to 129 tok/s |
| Eight users, median first token | 2.2 s | 6.4 to 7.4 s |
| Follow-up turn, 1,300 to 2,150 new tokens, first token (Dec 30) | 0.43 s | 1.48 s |
| Server ready, weights not in the page cache | 8.9 s | 24.6 s |

The rows for users are from v0.62.0, the other rows from builds on v0.61.0.

**New on Dec 30:** follow-up turns start 12 % sooner with Mistral and 17 % sooner with Flash-Next (`ckpt=1,join=1`), with the same answers. [Numbers and cost](docs/SPLIT.md#follow-up-turns).

**Images:** Mistral 5 Nano takes images: start it with `--vision`. The integrated GPU encodes them, so the card needs only 12 MiB more. A photo got its first token after 4.6 s, a second question about it after 0.2 s. While an image is encoded, other users wait. [Numbers and limits](docs/SPLIT.md#images).

**Prompt lanes:** `nlanes=2` reads long Mistral prompts in two lanes, one on each GPU in turn. Reading takes 16 to 24 % less time and the tokens stay the same. It has no effect while another user decodes. [Numbers](docs/SPLIT.md#prompt-lanes).

The numbers come from my own prompts, so do not compare them with the tables below. [Details](docs/SPLIT.md#measured).

**Settings:** `CRUCIBLE_SPLIT` turns the split on. I use `1,order=4,hot=FILE,nlanes=2,copies=own` for Mistral and `1,chunks=3,copies=own,dlanes=2,dlaneusers=6,wake=1,ckpt=1,join=1` for Swift. `CRUCIBLE_NEMO_LOAD` and `CRUCIBLE_FN_LOAD` turn on a faster load. [All settings](docs/SPLIT.md#crucible_split).

**Build and start** (short form, [complete commands](docs/SPLIT.md#build)):

```sh
cmake -G Ninja -S . -B build/split -DCMAKE_BUILD_TYPE=Release -DROCM_PATH=/opt/rocm -DHIPCC=/opt/rocm/bin/hipcc -DGPU_ARCH=gfx1151,gfx1100
ninja -C build/split lib/libcrucible_flashnext.so lib/libcrucible_nemochonk.so
cargo build --manifest-path rust/Cargo.toml --locked --release -p crucible-server --bin crucible
```

# Crucible

Crucible is a native C++/HIP and Rust inference engine for AMD Strix Halo (`gfx1151`). In `v0.62.0`, [Muse-Glimmer](docs/models/muse-glimmer.md) accepts still images. DeepSeek-V4.1 and GLM-5.3 encode images faster.

| Model | Pack (bold = measured; default unless noted) | 16K prefill | 1 stream (T=0 / Normal T)<br>real-world use (tok/s) | Copy (T=0)\*<br>benchmaxxed to compare (tok/s) | Multi-stream (T=0 / Normal T)<br>aggregate tok/s |
|---|---|---:|---:|---:|---:|
| **[NemoChonk Nano (Mistral 5 Nano)](docs/models/nemochonk.md)**<br>MTP-5/3 · `v0.58.2` | **`full-k54`** + lossless native prefill (vision)<br>96 to 128 GB · 1M ctx | **3,472** | **91.6 / 84.9** | **135.8**<br>`--lookup 7` | **205.9 / 191.1**<br>8 streams |
| **[Qwen 4 35B](docs/models/qwen4.md)**<br>MTP-7 · `v0.58.2` | EXL3 **`4.08 HQ`**, `4.5`, `5.05 bpw`<br>64 to 128 GB · 1M ctx | **4,673** | **126.2 / 117.9** | **365.4**<br>`--lookup 7` | **513.4 / 467.7**<br>16 streams |
| **[Qwen 3.8 Flash Next](docs/models/flash-next.md)**<br>MTP-7 · `v0.58.2` | EXL3 `3.05`, **`4.05`**, `4.18 bpw`<br>96 to 128 GB · 524K ctx | **2,367** | **81.2 / 77.7** | **196.6**<br>`--lookup 7` | **177.3 / 170.7**<br>8 streams |
| **[GLM 5.3 Flash](docs/models/glm5.md)**<br>MTP-3 · `v0.58.2` | EXL3 `2.60 bpw` (default `glm5`), **`91 GB` (`2.32 bpw`, `glm5-91g`)** (vision)<br>128 GB · 1M ctx | **762** | **30.7 / 29.9** | **63.6**<br>`--lookup 7` | **48.7 / 47.4**<br>4 streams |
| **[DeepSeek V4.1 Flash](docs/models/deepseek.md)**<br>DSpark 5 · `v0.58.2` | EXL3 `1.68`, **`1.60`**, `1.55 bpw` (vision)<br>128 GB + 189 GiB NVMe · 1M ctx | **1,136** | **36.3 / 27.7** | **59.3**<br>`--lookup 7` | **84.0 / 72.7**<br>8 streams |

*\* Copy on `v0.58.2`. See [Inkling-2-Mini](docs/models/inkling2.md), [Muse-Glimmer-1.5-30B](docs/models/muse-glimmer.md) and [Benchmarks](docs/BENCHMARKS.md).*

## Install and serve

**Prebuilt release (recommended)** into `~/crucible` (SHA-256 verified). It downloads no model and lists the models that fit your machine:

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

**Choose, serve and update** in the install folder. The first `serve` downloads the model:

```sh
./crucible models
./crucible serve nemochonk   # 64 GB machine: ./crucible serve qwen4
./crucible update
```

**Build from source** on system ROCm 10.2 (~9 minutes for all plugins):

<!-- results:start clone -->
```sh
git clone --branch v0.62.0 https://github.com/jaedync/crucible-strix-halo.git
cd crucible-strix-halo
./crucible setup
```
<!-- results:end clone -->

[Setup](docs/QUICKSTART.md) · [Build](docs/BUILD.md) · [Service](docs/QUICKSTART.md#run-as-a-service) · [Docker](docs/DOCKER.md) · [Clients](docs/OPENAI_CLIENTS.md) · [Updates](docs/UPDATES.md)

## What you need

- **Hardware:** AMD Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`). Use 64 to 128 GB as shown above.
- **OS:** Linux x86_64 (`GLIBC >= 2.36`).
- **ROCm:** Builds use system ROCm 10.2. Releases can install it (`./crucible setup --private-runtime yes`).
- **GPU memory:** Two kernel parameters expose unified memory to the GPU ([setup steps](docs/QUICKSTART.md#gpu-memory-kernel-parameters)).
- **Disk:** 16 to 125 GB per model or 305 GiB for DeepSeek on NVMe. Reserve up to 200 GiB for KV cache.

## Greedy vs sampled

Greedy decoding (`T=0`) selects the most likely token at each step.
Normal T uses each model's vendor sampling preset.
Cold 16K prefill uses real non-repeating Crucible source code with cache bypass (`cached=0`).
Multi-stream rates report aggregate decode throughput across active streams.
See [Benchmarks](docs/BENCHMARKS.md) for prompts, sampling presets, power, and GPU clocks.

## Benchmarks

### Unified five-family sweep

<!-- results:start sweep -->
<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-c1-dark.svg"><img src="docs/img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=1) 91.6 greedy / 84.9 sampled; Qwen4-35B (C=1) 126.2 greedy / 117.9 sampled; Flash-Next (C=1) 81.2 greedy / 77.7 sampled; GLM-5.3 (C=1) 30.7 greedy / 29.9 sampled; DeepSeek-V4.1 (C=1) 36.3 greedy / 27.7 sampled. v0.58.2, Dec 25, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-batch-dark.svg"><img src="docs/img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=8) 205.9 greedy / 191.1 sampled; Qwen4-35B (C=16) 513.4 greedy / 467.7 sampled; Flash-Next (C=8) 177.3 greedy / 170.7 sampled; GLM-5.3 (C=4) 48.7 greedy / 47.4 sampled; DeepSeek-V4.1 (C=8) 84.0 greedy / 72.7 sampled. v0.58.2, Dec 25, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-prefill-16k-dark.svg"><img src="docs/img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across five model families, in tokens per second: NemoChonk full-k54 3,472; Qwen4-35B 4.08 4,673; Flash-Next 4.05 2,367; GLM-5.3 91 GB 762; DeepSeek-V4.1 1.60 1,136. v0.58.2, Dec 25, 2026."></picture>
</p>

<sub>As of v0.58.2 (Dec 25, 2026): Radeon 8060S, ROCm 10.2, performance profile.</sub>
<!-- results:end sweep -->

Charts follow the 1 to 5 table order above.

[Chart data](docs/results.json) · [Benchmarks](docs/BENCHMARKS.md) · [Long context](docs/LONG_CONTEXT.md) · [History](docs/HISTORY.md) · [Rivals](docs/RIVALS.md)

`./crucible models` lists the repository, disk size and memory class of each model.

## Features

- Rust `crucible` server loads C++20 ROCm/HIP EXL3 and native MXFP4 plugins (`libcrucible_*.so`) in-process.
- Exact speculative decoding (MTP, DSpark, and DFlash2) verified by the target model ([Qwen4 limits](docs/QWEN4.md#batch-exactness)).
- Unified dynamic GPU KV pool with prefix sharing, LIFO pause and resume, SSD spill, and `/v1/crucible/kv-pool`.
- OpenAI Chat, OpenAI Responses (including Codex `namespace` tools), and Anthropic Messages APIs with vision, `--lora`, and up to 16 streams.
- [Kiln](https://github.com/jaedync/crucible-kiln): multi-model gateway and dashboard.

## Prime and abliterated modes

- **Prime mode (`<model>-prime`):** Built in and enabled by default on NemoChonk, Qwen 4 35B, and Flash Next, with no extra download. It widens active MoE experts during thinking and applies verified phase sampling, then returns to native routing for answers ([per-model guide](docs/PRIME.md)).
- **Abliterated mode (`--ablate <file>`):** Opt in and off by default. Pass a sidecar file to enable it. One process serves stock `<model>` and `<model>-ablit` (or `<model>-prime-ablit`) with isolated prefix caches ([sidecars and setup](docs/ABLITERATED.md)).

## Read more

- [NemoChonk](docs/models/nemochonk.md), [Qwen 4](docs/models/qwen4.md), [GLM 5.3](docs/models/glm5.md), [Why Crucible](docs/WHY_CRUCIBLE.md), [Architecture](docs/ARCHITECTURE.md), [Server](docs/SERVER.md), and [all documents](docs/README.md).
- [Changelog](CHANGELOG.md): changes and known limits for each release.
- [Security](SECURITY.md) and [remote access](docs/REMOTE_ACCESS.md). The server listens on `127.0.0.1` without TLS or a key; public binds require a key (`./crucible api-key`).
- [Updates](docs/UPDATES.md): update with `./crucible update` (`--check` reads GitHub only; automatic rollback on failure).

This is research software for one GPU architecture.

## Licenses

The engine uses Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
NemoChonk uses Mistral 5 Open-Weight. Qwen 4, Inkling, and Muse-Glimmer use Apache-2.0.
Flash Next uses Qwen Community 1.0. GLM 5.3 and DeepSeek use MIT. Hy4.1-flash uses Tencent HY.
See [model licenses](docs/THIRD_PARTY.md#model-weights). No weights are included.
