# One model on two GPUs

This page describes what my fork adds to [Crucible](https://github.com/jaedync/crucible-strix-halo) v0.63.0 (main at e8b64ac4).
The fork is not made or supported by the Crucible authors.
Please report problems with the split to this fork, not to them.

- [How it works](#how-it-works)
- [What you need](#what-you-need)
- [Build](#build)
- [Start](#start)
- [CRUCIBLE_SPLIT](#crucible_split)
- [Fast load](#fast-load)
- [Measured](#measured)
- [Limits](#limits)
- [Changes to Crucible](#changes-to-crucible)

## How it works

The integrated GPU of the Ryzen AI Max computes the MoE experts from system memory.
The Radeon RX 7900 XTX computes all other layers and holds the K/V cache.
In every layer the card sends rows to the integrated GPU and gets the expert outputs back, through pinned system memory.
The code is in [engine/split](../engine/split/README.md).
With `CRUCIBLE_SPLIT` unset, no split code runs.

Two models work: Mistral 5 Nano (called NemoChonk or Nano in the code) and Flash-Next.
I use Flash-Next with the Swift 1.5 weights.

## What you need

- A Ryzen AI Max+ 395 with Radeon 8060S (`gfx1151`) and 128 GB of memory. I have not tried less memory.
- A Radeon RX 7900 XTX (`gfx1100`, 24 GB). Mine is connected over USB4. I have not tried another card.
- ROCm. My build uses ROCm 10.1.
- The card at its normal voltage. On my card an undervolt of 50 mV gave wrong sums without an error.

| Model | Folder |
|---|---|
| Mistral 5 Nano | the checkpoint, and the `full-k54` trunk ([guide](models/nemochonk.md)) |
| Swift 1.5 Flash-Next | the EXL3 pack with 4.05 bpw, from `SharkWipf/Swift-1.5-Qwen3.8-Flash-Next-exl3` on Hugging Face |

## Build

The plugins need code for both GPUs, so `GPU_ARCH` has two names.
The release files of Crucible do not contain the split, and `./crucible update` would replace this build with one of them.

```sh
cmake -G Ninja -S . -B build/split -DCMAKE_BUILD_TYPE=Release \
  -DROCM_PATH=/opt/rocm -DHIPCC=/opt/rocm/bin/hipcc -DGPU_ARCH=gfx1151,gfx1100
ninja -C build/split lib/libcrucible_flashnext.so lib/libcrucible_nemochonk.so
cargo build --manifest-path rust/Cargo.toml --locked --release -p crucible-server --bin crucible
```

I build this way inside a Nix shell with ROCm 10.1. The paths under `/opt/rocm` are the usual ones; I did not test them.

## Start

The card must be HIP device 0 and the integrated GPU device 1.
On my machine HIP lists them the other way round, so I set `HIP_VISIBLE_DEVICES=1,0`.

Mistral 5 Nano:

```sh
export HIP_VISIBLE_DEVICES=1,0 CRUCIBLE_PLUGIN_DIR=$PWD/build/split/lib
export CRUCIBLE_SPLIT=1,order=4,nlanes=2,copies=own
export CRUCIBLE_NEMO_LOAD=fast,receipt=$HOME/nemo-load.receipt
rust/target/release/crucible serve --port 8000 --ctx 262144 --streams 8 \
  --trunk /models/mistral-5-nano-k54 --prefill-interleave 5 /models/mistral-5-nano
```

Add `--vision` for image input. Without the flag this start is text only, unlike a start on one GPU. See [Images](#images).

Swift 1.5 Flash-Next:

```sh
export HIP_VISIBLE_DEVICES=1,0 CRUCIBLE_PLUGIN_DIR=$PWD/build/split/lib
export CRUCIBLE_SPLIT=1,chunks=3,copies=own,dlanes=2,dlaneusers=6,wake=1,ckpt=1,join=1
export CRUCIBLE_FN_LOAD=fast,receipt=$HOME/fn-load.receipt
export CRUCIBLE_PLE_HOST=1 CRUCIBLE_PLE_FETCH=1 CRUCIBLE_COMPACT_STATE=1
export CRUCIBLE_DRAFT_HEAD=q2 CRUCIBLE_DRAFT_CHAIN=hc8
rust/target/release/crucible serve --port 8000 --ctx 262144 --streams 8 --kv-cache-dtype q8 \
  --prefill 4096 --prefill-interleave 5 --no-vision /models/swift-flash-next
```

The log must have a line `split: dense on device 0 (...), experts on device 1 (...)`.

### Hot experts for Mistral

`hot=FILE` puts a copy of the most used experts on the card. The file is a list of experts for one checkpoint.
`tools/nemo_hot_experts.py` makes it from your own texts; its help text has the steps.
My list has 4 GiB of experts. The measured numbers below use it.

## CRUCIBLE_SPLIT

The value is `0` (or unset), or a mode and then keys, with commas and no spaces: `1,chunks=3,copies=own`.
A key that is unknown, given twice or out of range stops the start with a message.
A key that the model does not support stops it too.

| Mode | Meaning |
|---|---|
| `0` or unset | no split |
| `1` | card and integrated GPU |
| `loopback` | both sides on device 0. Only for tests |

| Key | Values, default | Model | Meaning |
|---|---|---|---|
| `chunks=N` | 1 to 4; default 2 when `--prefill` allows it | Flash-Next | prompt lanes: parts of a prompt that both GPUs work on in turn. I use 3 |
| `chunks=N` | 1 or 2 | Nano | the same for Nano. I leave it out |
| `nlanes=N` | 1 or 2, default 1 | Nano | 2: a prompt launch of 8,192 rows or more runs as two lanes. The card prepares one while the integrated GPU computes the other. Not together with `chunks=2`. I use 2, see [Prompt lanes](#prompt-lanes) |
| `cardstates=N` | 0 or 1, default 1 | Nano | 1: a prompt state (31.7 MB) is copied on the card and goes to host memory after the first token, and the two newest states are restored from the card. 0: saved to host memory at once and restored from there. The tokens must be the same. Measured with the end-of-prompt change below: [follow-up turns](#follow-up-turns). See [below](#prompt-states-on-the-card) |
| `order=N` | 0 to 4, default 0 | Nano | order of the launches in a decode pass. Same arithmetic in all. I use 4 |
| `hot=FILE` | default none | Nano | list of experts that the card holds as well. The path must not have a comma |
| `hotrows=N` | 2 to 16, default 4 | Nano | the smallest decode pass that uses them. Needs `hot` |
| `draft=POLICY` | default: that of one GPU | Nano | `DEPTHS[:LEAD[:BAR]]`, for example `33332211:2.5:1.2`. My tests found no useful gain, and with four or more users some answers changed |
| `copies=own` | default off | Flash-Next; Nano only with `nlanes=2` | each copy direction of a prompt gets its own copy engine. This ended slow prompt launches of Flash-Next |
| `queues=own` | default off | Flash-Next | the bulk copies get the highest stream priority. No clear gain in my test |
| `wide=N` | 0 or 1, default 0 | Flash-Next | a prompt keeps launches of all lanes beside users that decode. Needs two lanes. Speed not measured |
| `sched=N` | 0 to 3, default 0 | Flash-Next | 1: collect prompts that come together. 2: a short prompt may pass a long one. 3: both. Speed not measured |
| `dlanes=N` | 1 or 2, default 1 | Flash-Next | 2: two decode lanes. The card prepares one while the integrated GPU computes the other. [Measured](#decode-lanes) |
| `dlaneusers=N` | 1 to 8, default 6 | Flash-Next | with more users in a pass, the pass runs as one. Needs `dlanes=2` |
| `wake=N` | 0 or 1, default 0 | Flash-Next | 1: a small launch keeps the integrated GPU awake during the drafts. About 2 % faster |
| `ckpt=N` | 0 or 1, default 0 | Flash-Next | 1: the newest prompt checkpoint also stays on the card. A follow-up turn loads it from there, and a new one goes to the host only after the first token. Takes 166 MB on the card, at most one K/V segment. I use 1, see [Follow-up turns](#follow-up-turns) |
| `join=N` | 0 or 1, default 0 | Flash-Next | 1: a prompt's launch up to its last page boundary (64 tokens) and the launch of the rest run as two lanes of one launch. The checkpoint at the boundary is taken in between, layer by layer. Same arithmetic. Not while other users decode between the layers. Needs `ckpt=1` and two lanes. I use 1, see [Follow-up turns](#follow-up-turns) |
| `local=N` | 0 or more, default 0 | both | this many MoE layers keep their experts on the card. For tests: the card has little room |
| `timeout=MS` | 100 to 600000, default 10000 | both | how long one GPU waits for the other before the engine stops |
| `serial` | default off | both | both GPUs wait for each other at every step. Slow, finds ordering faults |
| `trace=PATH` | default off | both | writes the wait time of each step to a file. Must be the last key |
| `dlanetest=FILE` | default none | Flash-Next | only for the tests of the decode lanes |

`dlanes=2` does not work with `local=N`, `CRUCIBLE_ROUTE_DUMP`, or `CRUCIBLE_GDN_VERIFY` other than 1.
With `nlanes=2` a launch still runs as one below 8,192 rows, when no prompt of a pack starts with 4,096 rows on each side,
when decode passes run between its layers, and with `CRUCIBLE_ROUTE_DUMP`. `local=N` is refused. The log says `first prompt
launch in two lanes` once, the reason of the first launch of 8,192 rows or more that ran as one, and the counts at the end. In a trace the lanes are 1 and 2. The lanes take 49.25 MiB more pinned
memory and, with `copies=own`, 128 KiB on the card.
`wake=1` does not work with `loopback` or `serial`.

### Follow-up turns

Measured on Dec 30, 2026, v0.62.0 with this split, one user, greedy, 32 new tokens. One start for each row. Seven follow-up turns:
five on a prompt of 36,000 to 51,000 tokens with thinking off, two on 10,000 to 14,000 tokens with thinking on. Each turn adds
1,300 to 2,150 tokens. The numbers are the average time to the first token. All answers were the same in every row of a model.

| | First token | Change |
|---|---:|---:|
| Mistral 5 Nano, before | 0.49 s | |
| Mistral 5 Nano, `cardstates=1` and two state saves fewer | 0.43 s | -12 % |
| Flash-Next, before | 1.78 s | |
| Flash-Next, `ckpt=1` | 1.64 s | -8 % |
| Flash-Next, `ckpt=1,join=1` | 1.48 s | -17 % |

The cost: the copy to the host now runs after the first token. With `ckpt=1` the second token comes 55 to 95 ms later, with
`join=1` as well 65 to 105 ms later. For Mistral it is 17 ms, seen only with thinking on. `ckpt=1` took one of 35 K/V segments.

### Prompt states on the card

With `cardstates=1` the card holds two places of 32,078,080 bytes, allocated at the start: one is normally used by the state
of the prompt, one by the state of the end of the turn. This is less than one segment of the K/V pool (402 MiB), so the pool
loses at most one. A state waits on the card until the second decode pass of its request. It is stored earlier when another
request opens or prefills, on a fork, a pause or a close, when the status is read, and when both places wait. Only a finished
download enters the store. A failed one ends the session, as any other lost device. States older than the last two come from
host memory.

With or without this key, and also without a split, Nano no longer saves two states that the empty thinking pair makes
redundant: the one at the last page border before the pair, and the one at the end of the prompt. With `--state-dir` it does.

The whole value is part of the identity of stored state. The split refuses a state folder (`--state-dir`) anyway.

## Fast load

`CRUCIBLE_NEMO_LOAD` (Nano) and `CRUCIBLE_FN_LOAD` (Flash-Next and Qwen4) change how the weights are read, never what is loaded.
Unset or `0` is the normal load. The value is a list with commas:

| Item | Meaning |
|---|---|
| `fast` | read with many threads, straight to both GPUs |
| `threads=N` | 1 to 32, default 12. Turns `fast` on |
| `receipt=FILE` | file with checksums of all blocks. Needs `fast` |
| `mirror=DIR` | folder on a second disk with copies of some weight files. Both disks are read at once. Needs `fast` |
| `trace` | print load times |
| `sums` | print checksums of the weights in GPU memory |

The first start with a receipt path hashes all weight files with SHA-256 and writes the receipt.
Later starts compare every block with the receipt. A damaged block stops the start.
After an update that reads other tensors or has a new receipt format, the next start hashes the files again and replaces the receipt.
The receipt finds damage. It does not protect against somebody who can change the weights and the receipt.
Without `receipt`, every start hashes the files.
Both switches also work on one GPU, without `CRUCIBLE_SPLIT`. The vision tower of Qwen4 is still read the normal way, without the receipt.
Hy4.1 has no switch and no receipt: its weights always go up with eight threads, to the same places as before.

## Measured

One machine: Ryzen AI Max+ 395 (Radeon 8060S), 128 GB, Radeon RX 7900 XTX over USB4, Linux 7.3.8, ROCm 10.1.
Date: Dec 28, 2026. Build: v0.61.0 with this split. Mistral ran with the prompt lanes; its two rows about the start are from the build before them. The four last rows of Flash-Next are from the build before the decode lanes.
Settings: those under [Start](#start), for Mistral also `hot=` with 4 GiB.
Greedy, thinking off, 512 new tokens. Tokens/s for eight users include the time for their prompts.

| | Mistral 5 Nano | Swift 1.5 Flash-Next |
|---|---:|---:|
| One user, code, prompt of about 5,000 tokens: decode | 227 tok/s | 134 tok/s |
| One user, prose, prompt of about 4,000 tokens: decode | not valid (1) | 113 tok/s |
| Eight users at once, prompts of about 3,000 tokens: all together (2) | 288 and 293 tok/s | 119 and 121 tok/s |
| Eight users: median time to the first token (2) | 2.7 and 2.1 s | 8.4 and 8.1 s |
| Prompt of 69,544 tokens: time to the first token | not measured | 21.3 s |
| Prompt of 249,761 tokens: time to the first token | 38.6 s | not measured |
| Server ready, weights not in the page cache | 8.9 s | 24.6 s |
| Server ready, weights in the page cache | 7.8 s | 22.0 s |
| Memory in use on the card | 22,734 MiB | 21,387 MiB |

1. The model stopped after 9 tokens.
2. Two runs. Other values are one run. In my tests equal runs with eight users differed by up to 15 %.

These numbers are not comparable with the tables of Crucible: the prompts and the machine are different.

I also compared tokens and hashes in fixed test cases with stored runs of older builds of this split.
`order=4` with the fast load and the prompt lanes (Nano), `copies=own` with the fast load, and the decode lanes (Flash-Next) gave no difference.

### Check with v0.62.0

The numbers above are from builds on v0.61.0. After the update to v0.62.0 I ran a short check of the server, also on Dec 28, 2026:

| | Mistral 5 Nano | Swift 1.5 Flash-Next |
|---|---:|---:|
| 16 fixed texts against the build on v0.61.0 | equal | equal |
| One user, code, decode | 226 tok/s | 134 tok/s |
| One user, prose, decode | not valid (1) | 114 tok/s |
| Eight users, all together (2) | 290 and 292 tok/s | 127 and 129 tok/s |
| Eight users, median time to the first token (2) | 2.2 and 2.2 s | 7.4 and 6.4 s |

I did not repeat the long exactness runs, the stress test and the conversation of 250,000 tokens on v0.62.0.

### Check with v0.63.0

The last build on v0.62.0 and the build on v0.63.0 (main at e8b64ac4), on Jan 1, 2027, one after the other. One run each:

| v0.62.0 to v0.63.0 | Mistral 5 Nano | Swift 1.5 Flash-Next |
|---|---:|---:|
| One user, decode, average of two prompts | 194 to 193 tok/s | 113 to 114 tok/s |
| Eight users, all together, with their prompts | 303 to 301 tok/s | 124 to 135 tok/s |
| Prompt of 13,546 / 14,840 tokens, first token | 1.83 to 1.83 s | 5.58 to 4.71 s |
| 12 users on eight slots, until the last answer | 33.6 to 34.0 s | 88 to 82 s |
| One conversation of 249,632 / 244,508 tokens | passed | passed |

Flash-Next gave the same answers in 11 conversation turns and 8 long prompts. Mistral gives other words from the second turn on:
v0.63.0 keeps the empty thinking block of an earlier answer in the history.

**My change to the queue:** v0.63.0 lets waiting requests take turns with running ones, after as few as 8 tokens. On the
Mistral split 12 users then needed 43 s. In this fork a turn lasts at least 256 tokens, and none ends while an accepted prompt is unread.

The split refuses LoRA adapters and NemoChonk Flash.

### Prompt lanes

Mistral 5 Nano, engine without the server, the same prompts in one start, equal tokens and logits:

| Prompt | One launch | `nlanes=2,copies=own` | Time |
|---:|---:|---:|---:|
| 8,192 tokens | 1.38 s | 1.16 s | -16 % |
| 16,384 tokens | 2.64 s | 2.01 s | -24 % |
| 100,000 tokens | 16.7 s | 13.7 s | -18 % |
| eight short prompts in one launch | 2.85 s | 2.25 s | -21 % |

In the server, a prompt of 249,761 tokens got its first token after 38.6 s, before that 45.5 s. The prompt of
100,000 tokens and the server are one run each, the other rows are the median of two runs.
Beside a user who decodes, the server reads a prompt in launches of 2,048 rows. They are too short for lanes, so nothing changes there.
Decode speed did not change.

### Decode lanes

Flash-Next, engine without the server, the same requests in one start, equal tokens. All users together:

| Users | One pass | `dlanes=2,wake=1` | |
|---:|---:|---:|---:|
| 1, two code prompts | 93 and 113 tok/s | 110 and 132 tok/s | +18 and +17 % |
| 1, two prose prompts | 81 and 85 tok/s | 96 and 102 tok/s | +19 and +20 % |
| 2 | 113 tok/s | 143 tok/s | +26 % |
| 4 | 164 tok/s | 186 tok/s | +13 % |
| 6 | 181 tok/s | 201 tok/s | +11 % |

Eight users run as one pass with `dlaneusers=6`. A pass of more than 16 rows uses another kernel for some matrices and rounds
differently, so lanes for eight users would not give the same bits.

### Images

Mistral 5 Nano with `--vision`, on v0.62.0, Dec 29, 2026. The vision tower runs on the integrated GPU.
It takes 3.6 GiB more system memory and 12 MiB on the card. The room for contexts stayed the same.

| Time to the first token | Split | Integrated GPU alone |
|---|---:|---:|
| Scan of a delivery note | 2.19 s | 2.46 s |
| Photo, prompt of 1,893 tokens | 4.55 s | 5.01 s |
| Two images in a prompt of about 18,300 tokens | 8.7 s | 13.1 s |
| Second question about the same photo | 0.24 s | 0.26 s |
| Two users, each with a new image, at once | 4.57 and 9.21 s | not measured |

Each value is one run. The answers named the right contents. 16 fixed texts were equal to those of the build without images, and decode stayed at 227 tok/s.
The second question uses the stored state of the first turn. Its answer had slightly different words than a cold start, with the same facts.

## Limits

- Images: only Nano, and only with `--vision`. I start Flash-Next with `--no-vision`.
- While the integrated GPU encodes a new image, no user gets a token. That was 7.5 seconds for an image of 1540 x 1540 pixels.
- Prompts with images are not packed with other prompts into one launch. That is the same on one GPU.
- Two models, one card type, tested on one machine.
- Nano needs the `full-k54` trunk. It refuses `--dflash`, `--draft-overlay`, `--ablate` and `--state-dir`.
- Flash-Next refuses, among others, `CRUCIBLE_EXACT=1`, `CRUCIBLE_ABLATE`, `--moe-top-k` and `--state-dir`. The message names the setting.
- With `--ctx 262144` the card has room for three full contexts of Nano (with 4 GiB of hot experts) or two of Flash-Next. All users share it.
- When one GPU does not answer within `timeout`, the engine stops. It does not go on with one GPU.
- `tools/split_fn_*.sh` are my measurement scripts. They need helper scripts that are not in this repository, and paths that fit my machine.
- The branch does not pass all style rules of Crucible: too many `CRUCIBLE_*` switches, some files too long, README too long.

## Changes to Crucible

The base is Crucible v0.63.0 (main at e8b64ac4) by jaedync, under the Apache License 2.0. The changes have the same license.
`LICENSE` and `NOTICE` are unchanged.
Each changed file of Crucible says so in a comment. `tools/layout_map.tsv` was changed too, but it cannot hold a comment.
`git diff e8b64ac4` shows all changes. In short:

- new: `engine/split/`, the `split_*` files of both models, `engine/exl3/fast_load.h`, their tests and tools
- changed: loading, memory plan, prompt and decode paths of both models, so that they can use the split
- new: `CRUCIBLE_NEMO_PROMPT_ROWS` for Nano, also without the split: 2048, 4096, 8192 or 16384 rows in one idle prompt pass
  ([NEMOCHONK_DESIGN.md](NEMOCHONK_DESIGN.md)). Below 8192, `nlanes=2` never runs
- changed: the server can send several waiting prompts to the engine in one launch
- changed: the Messages API accepts `context_management` with `clear_*` edits (and drops nothing) and `defer_loading` on tools
