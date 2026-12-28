// SPDX-License-Identifier: Apache-2.0
// The optional fields of a prefill_batch command, with one meaning for every engine: `decoders` run a verify pass after
// each `every` layers of the launches that read the prompts of `request_ids`.
#pragma once
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible {

// True for a valid prefill_batch with decoders, false for a command without them. All IDs of the command are different.
inline bool InterleavedPrefillBatch(const std::string& op, const std::set<std::string>& fields,
                                    const std::vector<uint64_t>& prompts, const std::vector<uint64_t>& decoders, int every) {
  if (op != "prefill_batch" || !fields.contains("decoders")) return false;
  std::set<uint64_t> ids(prompts.begin(), prompts.end());
  ids.insert(decoders.begin(), decoders.end());
  if (fields != std::set<std::string>{"op", "request_ids", "decoders", "every"} || prompts.empty() || decoders.empty() ||
      ids.size() != prompts.size() + decoders.size() || ids.contains(0) || every < 1 || every > 47)
    throw std::runtime_error("interleaved prefill_batch requires request_ids, other unique decoders, and every in [1,47]");
  return true;
}

}  // namespace crucible
