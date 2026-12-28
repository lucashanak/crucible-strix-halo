  // Members of class Loader: the fast load (CRUCIBLE_FN_LOAD=fast). Included by model.h inside the class.
  //
  // The tasks, their addresses and their conversions are those of the stock load. Only the reads change: many threads read
  // whole ranges of the shards once, compare them with the receipt, and run the tasks of a range on the checked bytes.

  // Pinned memory for one reader: the checked bytes, the converted ones, and a stream for each device.
  class FastReader {
   public:
    static constexpr size_t kConverted = size_t(20) << 20;
    FastReader(Loader& loader, bool split) : loader_(loader) {
      bytes_ = Pinned(fast_load::kBatchBytes);
      stage_ = Pinned(capacity_ = kConverted);
      HIP_OK(hipStreamCreateWithFlags(&card_, hipStreamNonBlocking));
      if (!split) return;
      const LoadDeviceScope scope(loader_.split_.experts_device);
      HIP_OK(hipStreamCreateWithFlags(&experts_, hipStreamNonBlocking));
    }
    ~FastReader() {
      if (experts_) { HIP_OK_CLEANUP(hipStreamSynchronize(experts_)); HIP_OK_CLEANUP(hipStreamDestroy(experts_)); }
      if (card_) { HIP_OK_CLEANUP(hipStreamSynchronize(card_)); HIP_OK_CLEANUP(hipStreamDestroy(card_)); }
      if (bytes_) HIP_OK_CLEANUP(hipHostFree(bytes_));
      if (stage_) HIP_OK_CLEANUP(hipHostFree(stage_));
      loader_.stage_live_.fetch_sub(held_);
    }
    FastReader(const FastReader&) = delete;
    FastReader& operator=(const FastReader&) = delete;
    // Memory for a read. A larger range than usual (lm_head) gets plain memory: it is converted, never sent as it is.
    uint8_t* Bytes(size_t n) {
      if (n <= fast_load::kBatchBytes) return bytes_;
      large_.reset(new uint8_t[n]);
      loader_.StageAdded(n);
      held_ += large_bytes_ = n;
      return large_.get();
    }
    void Copy(bool remote, uint8_t* to, const uint8_t* checked, size_t n) {
      if (large_) return Convert(remote, to, n, false, [&](uint8_t* out) { std::memcpy(out, checked, n); });
      Send(remote, to, checked, n);
    }
    template <class Fill> void Convert(bool remote, uint8_t* to, size_t n, bool clear, Fill fill) {
      if (used_ + n > capacity_) {
        Wait();
        if (n > capacity_) Resize(n);
      }
      uint8_t* const out = stage_ + used_;
      used_ += (n + 255) & ~size_t(255);
      if (clear) std::memset(out, 0, n);
      fill(out);
      Send(remote, to, out, n);
    }
    // After this the memory is free for the next read.
    void Finish() {
      Wait();
      if (capacity_ > kConverted) Resize(kConverted);
      if (!large_) return;
      large_.reset();
      loader_.stage_live_.fetch_sub(large_bytes_);
      held_ -= large_bytes_;
    }

   private:
    uint8_t* Pinned(size_t n) {
      uint8_t* p = nullptr;
      HIP_OK(hipHostMalloc(&p, n, hipHostMallocPortable));
      loader_.StageAdded(n);
      held_ += n;
      return p;
    }
    void Resize(size_t n) {
      HIP_OK(hipHostFree(std::exchange(stage_, nullptr)));
      loader_.stage_live_.fetch_sub(capacity_);
      held_ -= capacity_;
      stage_ = Pinned(capacity_ = n);
    }
    void Send(bool remote, uint8_t* to, const uint8_t* from, size_t n) {
      std::optional<LoadDeviceScope> scope;
      if (remote) scope.emplace(loader_.split_.experts_device);
      HIP_OK(hipMemcpyAsync(to, from, n, hipMemcpyHostToDevice, remote ? experts_ : card_));
    }
    void Wait() {
      if (experts_) HIP_OK(hipStreamSynchronize(experts_));
      HIP_OK(hipStreamSynchronize(card_));
      used_ = 0;
    }
    Loader& loader_;
    uint8_t *bytes_ = nullptr, *stage_ = nullptr;
    std::unique_ptr<uint8_t[]> large_;
    size_t capacity_ = 0, used_ = 0, large_bytes_ = 0, held_ = 0;
    hipStream_t card_ = nullptr, experts_ = nullptr;
  };

  // False: nothing was loaded, and the stock load must run.
  bool FastRun() {
    const auto refuse = [](const char* why) {
      std::fprintf(stderr, "Flash-Next: the fast load cannot read this checkpoint (%s): stock load\n", why);
      return false;
    };
    if (!huff_jobs_.empty()) return refuse("BF16 matrices for the Huffman code");
    // Every tensor that is read, by shard.
    std::map<std::string, std::set<std::pair<uint64_t, std::string>>> used;
    const auto use = [&](const std::string& name) {
      const auto& t = Info(name);
      used[t.file].insert({t.begin, name});
    };
    for (const Task& t : tasks_) {
      if (t.sources.empty()) return refuse("a tensor with a conversion of its own");
      for (const auto& name : t.sources) {
        if (Info(name).file != Info(t.sources[0]).file) return refuse("one matrix lies in two shards");
        use(name);
      }
    }
    for (const auto& name : host_reads_) use(name);
    struct Entry { std::string name; uint64_t start, end; };
    fast_load::Catalog catalog;
    std::unordered_map<std::string, int> shard_of;
    std::vector<const uint8_t*> mapped;
    for (const auto& [file, names] : used) {
      if (file.find('/') != file.npos) return refuse("a draft sidecar");
      const auto header = ck_.HeaderText(file);
      std::vector<Entry> entries;
      uint64_t bytes = 0;
      for (const auto& [begin, name] : names) {
        const auto& t = Info(name);
        entries.push_back({name, t.begin - 8 - header.size(), t.end - 8 - header.size()});
        bytes += t.end - t.begin;
      }
      shard_of.emplace(file, int(mapped.size()));
      mapped.push_back(ck_.Mapping(file).data());
      // The file of the n-gram table: its rows are read during serving, not here.
      catalog.Add(file, header, entries, bytes * 2 > ck_.Mapping(file).size());
    }

    tasks_ = SplitDirectTasks(std::move(tasks_), fast_load::kBlock);
    std::vector<FastTask> reads;
    for (uint32_t i = 0; i < tasks_.size(); ++i) {
      const Task& t = tasks_[i];
      const int shard = shard_of.at(Info(t.sources[0]).file);
      FastTask read{i, shard, ~uint64_t(0), 0, ToExperts(t) ? 0 : t.bytes};
      for (const auto& name : t.sources) read.begin = std::min(read.begin, Info(name).begin), read.end = std::max(read.end, Info(name).end);
      if (t.direct && read.end - read.begin > fast_load::kBlock) {
        read.piece = true;
        read.begin = uint64_t(static_cast<const uint8_t*>(t.direct) - mapped[size_t(shard)]);
        read.end = read.begin + t.bytes;
      }
      reads.push_back(read);
    }

    const crucible::FatalMode mode = crucible::CurrentFatalMode();
    try {
      FastPlan plan = PlanFastBatches(catalog, std::move(reads));
      fast_load::Source source(dir_, fast_.mirror, std::move(catalog), "Flash-Next");
      source.Verify(fast_.receipt);
      trace_("shards bound to the receipt");
      for (const auto& name : host_reads_) {
        const auto& t = Info(name);
        std::vector<uint8_t> checked(t.end - t.begin);
        source.Read(name, 0, checked.data(), checked.size());
        if (std::memcmp(checked.data(), ck_.Data(name), checked.size())) source.Damaged(name, source.Tensors().At(name).shard);
      }
      fast_load::Queue queue(std::move(plan.batches), source);
      const int copies = source.HasMirror() ? std::max(4, fast_.threads / 2) : 0;
      std::vector<std::unique_ptr<FastReader>> readers(size_t(fast_.threads + copies));
      std::atomic<uint64_t> card_left{0};
      for (const Task& t : tasks_) if (!ToExperts(t)) card_left += t.bytes;
      fast_load::Crew crew;
      fast_load::ReadAll(source, queue, fast_.threads, copies, crew,
        [&](int w, size_t bytes) {
          auto& reader = readers[size_t(w)];
          if (!reader) reader = std::make_unique<FastReader>(*this, bool(expert_arena_));
          return reader->Bytes(bytes);
        },
        [&](int w, const fast_load::Batch& b, const uint8_t* checked) {
          auto& reader = *readers[size_t(w)];
          const View view{mapped[size_t(b.shard)] + b.at, size_t(b.bytes), checked};
          struct Use {
            explicit Use(const View& v) { view_ = &v; }
            ~Use() { view_ = nullptr; }
          } use_view(view);
          uint64_t card = 0;
          for (const uint32_t i : plan.tasks[b.id]) {
            const Task& t = tasks_[i];
            const bool remote = ToExperts(t);
            if (t.direct) reader.Copy(remote, t.dst, At(static_cast<const uint8_t*>(t.direct), t.bytes), t.bytes);
            else reader.Convert(remote, t.dst, t.bytes, fast_.sums, t.fill);
            if (!remote) card += t.bytes;
            ++ndone_;
          }
          reader.Finish();
          if (card && card_left.fetch_sub(card) == card) trace_("the card has its weights");
        });
      crew.Join();
      readers.clear();
    } catch (const crucible::FatalError&) {
      throw;
    } catch (const std::exception& e) {
      const crucible::FatalScope scope(mode);
      Die(e.what());
    }
    tasks_.clear();
    return true;
  }
  bool ToExperts(const Task& t) const { return expert_arena_ && expert_arena_->Owns(t.dst); }

  // Checksums of the weights in device memory, in the order of the tasks: equal lines mean equal weights at equal places.
  // Not in them: the pointer tables of the experts (addresses), and the n-gram rows (never loaded).
  void PrintSums(const Model& m, const std::vector<std::pair<uint8_t*, size_t>>& written) {
    std::vector<uint32_t> sums(written.size());
    std::atomic<size_t> next{0};
    fast_load::Crew crew;
    for (int w = 0; w < fast_.threads; ++w) crew.Start([&] {
      std::vector<uint8_t> host;
      for (size_t i; !crew.stop && (i = next++) < written.size();) {
        const auto [p, bytes] = written[i];
        std::optional<LoadDeviceScope> scope;
        if (expert_arena_ && expert_arena_->Owns(p)) scope.emplace(split_.experts_device);
        host.resize(bytes);
        HIP_OK(hipMemcpy(host.data(), p, bytes, hipMemcpyDeviceToHost));
        sums[i] = fast_load::BlockSum(host.data(), bytes);
      }
    });
    crew.Join();
    const char* const names[] = {"experts device", "card static arena", "card arena"};
    for (int group = 0; group < 3; ++group) {
      Sha256 hash;
      size_t count = 0, bytes = 0;
      for (size_t i = 0; i < written.size(); ++i) {
        const auto [p, n] = written[i];
        const int of = expert_arena_ && expert_arena_->Owns(p) ? 0 : p >= m.static_base && p < m.static_base + m.static_bytes ? 1 : 2;
        if (of != group) continue;
        const uint64_t record[2] = {n, sums[i]};
        hash.Update(reinterpret_cast<const uint8_t*>(record), sizeof(record));
        ++count, bytes += n;
      }
      std::fprintf(stderr, "fn load sums: %s: %zu pieces, %zu bytes, %s\n", names[group], count, bytes, hash.HexDigest().c_str());
    }
    trace_("checksums of the device memory");
  }
