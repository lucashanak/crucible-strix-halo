// The state of the extra passes of a looped trunk (CRUCIBLE_LOOP_ADAPTER). Included by engine.hip only.
#pragma once
#include <utility>
#include <vector>

#include "sequence_state.h"

namespace crucible {

// Fixed pre-allocated pass banks owned by Engine when CRUCIBLE_LOOP_ADAPTER sets banks=N.
struct LoopPassBankStorage {
  struct GdnBuffers {
    float* state = nullptr;
    float* hist = nullptr;
    float* pend = nullptr;
  };
  int bank_ctx = 0;
  std::vector<QsaCache> qsa;
  std::vector<GdnBuffers> gdn;
  LoopPassBankStorage() = default;
  LoopPassBankStorage(const LoopPassBankStorage&) = delete;
  LoopPassBankStorage& operator=(const LoopPassBankStorage&) = delete;
  LoopPassBankStorage(LoopPassBankStorage&& other) noexcept
      : bank_ctx(other.bank_ctx), qsa(std::move(other.qsa)), gdn(std::move(other.gdn)) {
    other.qsa.clear();
    other.gdn.clear();
  }
  LoopPassBankStorage& operator=(LoopPassBankStorage&& other) noexcept {
    if (this != &other) {
      Free();
      bank_ctx = other.bank_ctx;
      qsa = std::move(other.qsa);
      gdn = std::move(other.gdn);
      other.qsa.clear();
      other.gdn.clear();
    }
    return *this;
  }
  ~LoopPassBankStorage() { Free(); }
  void Free() noexcept {
    for (auto& c : qsa) {
      if (__half* p = std::exchange(c.k, nullptr)) HIP_OK_CLEANUP(hipFree(p));
      if (__half* p = std::exchange(c.v, nullptr)) HIP_OK_CLEANUP(hipFree(p));
      if (float* p = std::exchange(c.ik_raw, nullptr)) HIP_OK_CLEANUP(hipFree(p));
      if (QsaPoolElem* p = std::exchange(c.ik_pool, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    }
    for (auto& g : gdn) {
      if (float* p = std::exchange(g.state, nullptr)) HIP_OK_CLEANUP(hipFree(p));
      if (float* p = std::exchange(g.hist, nullptr)) HIP_OK_CLEANUP(hipFree(p));
      if (float* p = std::exchange(g.pend, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    }
    qsa.clear();
    gdn.clear();
  }
  std::vector<DeviceSpan> Spans() const {
    std::vector<DeviceSpan> spans;
    for (const auto& c : qsa) {
      const auto kv_desc = KvqLayoutDesc(c.kv_layout);
      spans.push_back({c.k, size_t(bank_ctx) * kv_desc.k_pos_bytes});
      spans.push_back({c.v, size_t(bank_ctx) * kv_desc.v_pos_bytes});
      spans.push_back({c.ik_raw, size_t(c.raw_slots ? c.raw_slots : bank_ctx) * 128 * sizeof(float)});
      spans.push_back({c.ik_pool, QsaPoolBytes(bank_ctx, c.pool_bf16)});
    }
    const size_t pend_bytes = SequenceState::PendBytes();
    for (const auto& g : gdn) {
      spans.push_back({g.state, kGdnStateBytes});
      spans.push_back({g.hist, kGdnHistBytes});
      spans.push_back({g.pend, pend_bytes});
    }
    return spans;
  }
};

}  // namespace crucible
