# engine/split: charter

Rank 1. The runtime of the two-device split: the MoE experts run on the
integrated GPU, all other layers on a discrete card that is HIP device 0.

## Interface

- `plan.h`: the value of the split switch, serials, the order check of a hop
  and the memory check. Host only.
- `split.h`, `split.hip`: device scopes, memory on a fixed device, pinned host
  memory, and channels that carry rows between the devices.
- `signal_types.h`, `signal.h`: the values that a model kernel takes when it
  publishes or waits itself, and their device code.

A channel with `one_way` carries rows from the card to the experts only. Nano uses one for the outputs of its hot
experts (`hot=FILE`): the card computes them beside the experts' device, which merges them before it adds the outputs of
a row. So a pass with hot experts has two hops from the card and one back.

A line of `trace=FILE` is `channel way slot serial wait_us start_us units`. `start_us` is on the clock of the device
that waits: compare it only between receives of the same way. `units` is the number that `Publish(kOut)` got for this hop
(the rows of a decode pass), on both ways, or 0. `tools/split_fn_trace.py` reads the decode passes of Flash-Next.
A hop whose `Begin` got a `HopNote` has two more columns, `lane users`: the decode lane (0: the whole pass) and the
number of users in the pass. Flash-Next notes them only with `dlanes=2`, Nano only for prompt launches in lanes (`nlanes=2`).

A `bulk` channel has two streams of its own on the card. HIP may put them on the hardware queue of the dense stream,
which costs the overlap. `queues=own` (Flash-Next) gives them the highest stream priority, which has queues of its own.
`copies=own` (Flash-Next, and Nano with `nlanes=2`) gives each of the two its own copy engine, see `Channel::Claim`.
The start stops when the card has no priority above normal, or `DEBUG_HIP_IGNORE_STREAM_PRIORITY` is set.

Decode lanes (`dlanes=2`, Flash-Next, `runtime/decode_lanes.h`) cut a decode pass in two, so the card computes lane B
while the experts of lane A run. Their channel has two slots. One user's rows are cut in the middle; two to
`dlaneusers=N` users are dealt whole. A pass with more users, one row or a local layer runs as one.

Prompt lanes of Nano (`nlanes=2`, `model/nemochonk/prompt_lanes.h`) cut a prompt launch in two. The host launches the
blocks A0 B0 A1 B1 and so on, one block for each layer with experts. The prompt channel has two slots.

`wake=1` (Flash-Next, `runtime/split_wake.h`) starts a small launch on the experts' device after the last hop of a decode
pass, so the device does not go idle during the drafts. It ends at the next pass's first hop, before a prompt chunk, on an
abort, on shutdown, or after 4 ms.

Images of Nano (`--vision`, `model/nemochonk/split_vision.h`): the vision tower and its scratch are on the experts'
device. An image is encoded there between two passes, so no hop is open. The card gets the embeddings from the host and
puts them into the input of a pass before its first hop.

The model side is not here. Flash-Next: `runtime/split_*`,
`layers/split_experts_kernels.h`. Nano: `model/nemochonk/split_*`.

## Invariants

- The card stays the current device. Work for the experts' device runs inside
  a `DeviceScope`.
- Rows and flags cross in coherent pinned memory only. A flag in card memory
  never arrives.
- The producer of a hop is enqueued before its waiter.
- The host does not wait per hop. It calls `Runtime::Check` after its own wait,
  before a token, a logit or a checkpoint leaves the engine.
- A failed hop is final: the abort word is sticky and both devices drain.
- With the switch off, `Runtime::Open` returns null and nothing here runs.

## Allowed includes

- `engine/gfx1151/` and the leaves. No format, no model.
