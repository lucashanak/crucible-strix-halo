// SPDX-License-Identifier: Apache-2.0
// Host side of the fast weight loads (CRUCIBLE_NEMO_LOAD, CRUCIBLE_FN_LOAD). No HIP: the CPU tests use this header too.
//
// A fast load reads every byte once with many threads and compares it with a receipt: the CRC-32C of each block of each
// tensor, taken in a start that hashed the shards with SHA-256. Only a checked byte reaches a device, whatever file or disk
// it came from. CRC-32C finds damage, not a deliberate change by somebody who can also write the receipt.
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../runtime/fatal.h"
#include "../runtime/sha256.h"

namespace crucible::fast_load {

// <switch> = unset | "" | "0"  -> the stock load
//   = key[,key...]: fast | threads=N (1..32, implies fast) | receipt=FILE | mirror=DIR | trace | sums
// receipt: where the block checksums are kept; without it every start hashes the shards. mirror: a directory on another
// disk with copies of some shards; both disks are read at once. trace: times on stderr. sums: checksums of all weights in
// device memory on stderr. trace and sums also work with the stock load.
struct Options {
  bool fast = false, trace = false, sums = false;
  int threads = 12;
  std::string receipt, mirror;
};
// `name`: the switch, for the message.
inline Options ParseOptions(const char* text, const std::string& name) {
  Options o;
  std::string_view rest = text ? text : "";
  if (rest.empty() || rest == "0") return o;
  const auto refuse = [&](std::string_view item) {
    throw std::invalid_argument(name + ": bad item '" + std::string(item) + "'. Accepted: 0, or a comma list of "
                                "fast, threads=N (1..32), receipt=FILE, mirror=DIR, trace, sums");
  };
  while (true) {
    const size_t comma = rest.find(',');
    const auto item = rest.substr(0, comma);
    const size_t equals = item.find('=');
    const auto key = item.substr(0, equals), value = equals == item.npos ? std::string_view() : item.substr(equals + 1);
    if (item == "fast") o.fast = true;
    else if (item == "trace") o.trace = true;
    else if (item == "sums") o.sums = true;
    else if (key == "threads") {
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), o.threads);
      if (value.empty() || error != std::errc() || end != value.data() + value.size() || o.threads < 1 || o.threads > 32) refuse(item);
      o.fast = true;
    }
    else if (key == "receipt" && !value.empty()) o.receipt = value;
    else if (key == "mirror" && !value.empty()) o.mirror = value;
    else refuse(item);
    if (comma == rest.npos) break;
    rest.remove_prefix(comma + 1);
  }
  if (!o.fast && (!o.receipt.empty() || !o.mirror.empty())) refuse("receipt or mirror without fast");
  return o;
}

class Trace {
 public:
  Trace(bool on, const char* model) : on_(on), model_(model), start_(std::chrono::steady_clock::now()) {}
  void operator()(const char* what) const {
    if (on_) std::fprintf(stderr, "%s load %7.3f s %s\n", model_, std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count(), what);
  }
 private:
  bool on_;
  const char* model_;
  std::chrono::steady_clock::time_point start_;
};

// Checksum of one block: CRC-32C over four interleaved lanes of 64-bit words, then over the lanes and the tail.
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
__attribute__((__target__("sse4.2"))) inline uint32_t BlockSum(const uint8_t* p, size_t n) {
  uint64_t lane[4] = {1, 2, 3, 4};
  uint64_t w;
  for (; n >= 32; p += 32, n -= 32)
    for (int i = 0; i < 4; ++i) {
      std::memcpy(&w, p + 8 * i, 8);
      lane[i] = __builtin_ia32_crc32di(lane[i], w);
    }
  uint64_t sum = 0xffffffffu;
  for (const uint64_t v : lane) sum = __builtin_ia32_crc32di(sum, v);
  for (; n; ++p, --n) sum = __builtin_ia32_crc32qi(uint32_t(sum), *p);
  return ~uint32_t(sum);
}
#else
inline uint32_t BlockSum(const uint8_t*, size_t) { return 0; }
#endif

inline void Need(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
// A regular file with checked reads. Messages hold the name, not the folder.
class File {
 public:
  explicit File(const std::string& path)
      : name_(path.substr(path.find_last_of('/') + 1)), fd_(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)) {
    Need(fd_ >= 0, name_ + ": cannot open: " + std::strerror(errno));
    struct stat s{};
    if (fstat(fd_, &s) || !S_ISREG(s.st_mode) || s.st_size <= 0) {
      close(fd_);
      throw std::runtime_error(name_ + ": not a nonempty regular file");
    }
    size = uint64_t(s.st_size);
    changed = std::to_string(s.st_mtim.tv_sec) + "." + std::to_string(s.st_mtim.tv_nsec);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() { close(fd_); }
  void Read(uint64_t at, void* to, uint64_t n) const {
    Need(at <= size && n <= size - at, name_ + ": truncated file");
    for (auto* dst = static_cast<uint8_t*>(to); n;) {
      const auto got = pread(fd_, dst, n, off_t(at));
      if (got < 0 && errno == EINTR) continue;
      Need(got > 0, name_ + ": read failed: " + (got ? std::strerror(errno) : "short file"));
      at += uint64_t(got), dst += got, n -= uint64_t(got);
    }
  }
  uint64_t size = 0;
  std::string changed;  // the modification time

 private:
  std::string name_;
  int fd_;
};

// Checksums cover blocks of 12 MiB, counted from the start of each tensor.
inline constexpr uint64_t kBlock = 12ull << 20;

struct Extent {
  int shard = -1;
  uint64_t at = 0, bytes = 0;  // in the shard file
  uint32_t block = 0;          // index of the first block
};
// The tensors that a load may read, in file order, and the files that hold them.
struct Catalog {
  struct Item { std::string name; Extent extent; };
  struct Shard {
    std::string file;
    uint64_t head_bytes = 0;  // length field and header
    std::string head_hash;    // SHA-256 of these bytes: the tensor names and offsets below came from them
    bool whole = true;        // false: only the listed tensors are hashed (a file with a table that is not loaded)
  };
  std::vector<Shard> shards;
  std::vector<Item> items;
  std::unordered_map<std::string, uint32_t> index;
  uint32_t blocks = 0;
  // `header`: the JSON text that `entries` (name, start, end in the payload; in file order) were parsed from.
  template<class Entries> void Add(std::string file, std::string_view header, const Entries& entries, bool whole = true) {
    const int shard = int(shards.size());
    const uint64_t n = header.size(), base = 8 + n;
    Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(&n), 8);
    hash.Update(reinterpret_cast<const uint8_t*>(header.data()), header.size());
    shards.push_back({std::move(file), base, hash.HexDigest(), whole});
    for (const auto& e : entries) {
      index.emplace(e.name, uint32_t(items.size()));
      items.push_back({e.name, {shard, base + e.start, e.end - e.start, blocks}});
      blocks += uint32_t((e.end - e.start + kBlock - 1) / kBlock);
    }
  }
  const Extent& At(const std::string& name) const { return items[index.at(name)].extent; }
};

// File: a text line that names the shards, the block sums, and the SHA-256 of both.
// Version 2: the line holds the SHA-256 of the length field and header of each shard. The sums alone say which bytes are at
// an offset, not which tensor they are.
// Version 3: also a SHA-256 of the list of tensors. The sums are numbered in the order of that list, and a build with other
// settings can read other tensors from the same shards.
class Receipt {
 public:
  std::vector<uint32_t> sums;
  // `ids`: per shard, what else the receipt is bound to (a pinned SHA-256, or size and time).
  static std::string Head(const Catalog& catalog, std::span<const std::string> ids) {
    std::string s = "crucible-load-receipt 3 block " + std::to_string(kBlock) + " count " + std::to_string(catalog.blocks) +
                    " tensors " + ListHash(catalog);
    for (size_t i = 0; i < ids.size(); ++i) s += " " + ids[i] + " " + catalog.shards[i].head_hash;
    return s + "\n";
  }
  // SHA-256 over name, shard, offset and size of each item, in order.
  static std::string ListHash(const Catalog& catalog) {
    Sha256 hash;
    for (const auto& [name, e] : catalog.items) {
      const uint64_t numbers[4] = {name.size(), uint64_t(e.shard), e.at, e.bytes};
      hash.Update(reinterpret_cast<const uint8_t*>(numbers), sizeof numbers);
      hash.Update(reinterpret_cast<const uint8_t*>(name.data()), name.size());
    }
    return hash.HexDigest();
  }
  // Empty: loaded. Otherwise why there is no usable receipt for exactly these shards. The caller then hashes them.
  std::string Load(const std::string& path, const std::string& head, size_t count) {
    if (access(path.c_str(), F_OK)) return "there is no receipt yet";
    try {
      const File file(path);
      const size_t body = head.size() + count * 4;
      std::string all(std::min<uint64_t>(file.size, body + 64), '\0');
      file.Read(0, all.data(), all.size());
      if (all.starts_with("crucible-nemo-receipt 1 ")) return "the receipt has the old format without the shard headers";
      if (all.starts_with("crucible-load-receipt 2 ")) return "the receipt has the old format without the list of tensors";
      // The same shards, and only the count or the list differs: nothing is damaged.
      if (all.compare(0, head.size(), head) && SameShards(all, head)) return "the receipt is for another set of tensors of these shards and is made again";
      if (all.compare(0, head.size(), head)) return "the receipt is not one of these shards and this format";
      if (file.size != body + 64) return "the receipt is damaged";
      Sha256 hash;
      hash.Update(reinterpret_cast<const uint8_t*>(all.data()), body);
      if (all.compare(body, 64, hash.HexDigest())) return "the receipt is damaged";
      sums.resize(count);
      std::memcpy(sums.data(), all.data() + head.size(), count * 4);
      return "";
    } catch (const std::exception& e) { return e.what(); }
  }
  // For shards without pinned hashes. An intact receipt that knows a shard with this size and time, but with another header:
  // the shard was changed, and hashing it again would only accept the change. Returns the number of that shard, or -1.
  static int Changed(const std::string& path, const Catalog& catalog, std::span<const std::string> ids) {
    std::string all;
    try {
      const File file(path);
      all.resize(file.size);
      file.Read(0, all.data(), all.size());
    } catch (const std::exception&) { return -1; }
    if ((!all.starts_with("crucible-load-receipt 2 ") && !all.starts_with("crucible-load-receipt 3 ")) || all.size() < 64) return -1;
    Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(all.data()), all.size() - 64);
    if (all.compare(all.size() - 64, 64, hash.HexDigest())) return -1;
    const std::string head = " " + all.substr(0, all.find('\n')) + " ";
    for (size_t i = 0; i < ids.size(); ++i)
      if (head.find(" " + ids[i] + " ") != head.npos && head.find(" " + ids[i] + " " + catalog.shards[i].head_hash + " ") == head.npos) return int(i);
    return -1;
  }
  // Complete or absent: a temporary file of its own, then a rename. False costs only the next start.
  bool Store(const std::string& path, const std::string& head) const {
    std::string all = head;
    all.append(reinterpret_cast<const char*>(sums.data()), sums.size() * 4);
    Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(all.data()), all.size());
    all += hash.HexDigest();
    Sweep(path);
    std::string tmp = path + ".tmpXXXXXX";
    const int fd = mkostemp(tmp.data(), O_CLOEXEC);
    if (fd < 0) return false;
    bool ok = !fchmod(fd, 0644);
    for (size_t at = 0; ok && at < all.size();) {
      const auto n = write(fd, all.data() + at, all.size() - at);
      if (n < 0 && errno == EINTR) continue;
      ok = n > 0;
      if (ok) at += size_t(n);
    }
    ok = !fsync(fd) && ok;
    ok = !close(fd) && ok;
    ok = ok && !rename(tmp.c_str(), path.c_str());
    if (!ok) unlink(tmp.c_str());
    return ok;
  }

 private:
  // `all` starts with a head of version 3 that names the shards of `head`: the text after the hash of the list is equal.
  static bool SameShards(const std::string& all, const std::string& head) {
    const auto shards = [](const std::string& text) {
      const size_t list = text.find(" tensors "), end = text.find('\n');
      return list == text.npos || end == text.npos || end < list + 9 + 64 ? std::string() : text.substr(list + 9 + 64, end - list - 9 - 64);
    };
    return all.starts_with("crucible-load-receipt 3 ") && !shards(head).empty() && shards(all) == shards(head);
  }
  // Temporary files of starts that were killed: the prefix and the six characters of mkostemp. Another start may be writing
  // one now, so only old ones go.
  static void Sweep(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == path.npos ? "." : path.substr(0, slash + 1), prefix = path.substr(slash + 1) + ".tmp";
    DIR* const list = opendir(dir.c_str());
    if (!list) return;
    const auto drawn = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    while (const dirent* e = readdir(list)) {
      const std::string name = e->d_name, full = dir + "/" + name;
      struct stat s{};
      if (name.starts_with(prefix) && name.size() == prefix.size() + 6 && std::all_of(name.begin() + ptrdiff_t(prefix.size()), name.end(), drawn) &&
          !lstat(full.c_str(), &s) && S_ISREG(s.st_mode) && std::time(nullptr) - s.st_mtime > 3600)
        unlink(full.c_str());
    }
    closedir(list);
  }
};

// Threads that run inside a fatal scope of the caller. The first failure stops the others and is thrown by Join.
class Crew {
 public:
  ~Crew() { stop = true; if (on_stop) on_stop(); Wait(); }
  template<class F> void Start(F work) {
    threads_.emplace_back([this, work = std::move(work), mode = CurrentFatalMode()]() mutable {
      const FatalScope scope(mode);
      try { work(); } catch (...) { Fail(std::current_exception()); }
    });
  }
  void Fail(std::exception_ptr error) {
    { const std::lock_guard<std::mutex> lock(mutex_); if (!error_) error_ = error; }
    stop = true;
    if (on_stop) on_stop();
  }
  void Check() { const std::lock_guard<std::mutex> lock(mutex_); if (error_) std::rethrow_exception(error_); }
  void Join() { Wait(); Check(); }
  std::atomic<bool> stop{false};
  std::function<void()> on_stop;  // wakes waiting threads; set before the first Start

 private:
  void Wait() { for (auto& t : threads_) if (t.joinable()) t.join(); }
  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::exception_ptr error_;
};

// How long a copy may take to answer, and for tests: called before the copies are opened and before each read of a copy
// (copy), and after each stall message (stall).
struct CopyHooks {
  std::chrono::milliseconds stall_after{10000};
  std::function<void()> copy;
  std::function<void(int)> stall;
};
// The open shards, the optional copies, and the checksums that every read must match.
class Source {
 public:
  // `model`: the start of each message.
  Source(const std::string& root, const std::string& mirror, Catalog catalog, std::string model, CopyHooks use = {})
      : hooks(std::move(use)), catalog_(std::move(catalog)), mirror_(mirror), model_(std::move(model)),
        files_(catalog_.shards.size()), copies_(catalog_.shards.size()) {
    for (size_t i = 0; i < files_.size(); ++i) files_[i] = std::make_unique<File>(root + "/" + catalog_.shards[i].file);
    if (!mirror.empty()) OpenCopies(mirror);
  }
  const Catalog& Tensors() const { return catalog_; }
  bool Mirrored(int shard) const { return copies_[size_t(shard)] && mirror_ok_; }
  bool HasMirror() const {
    return mirror_ok_ && std::any_of(copies_.begin(), copies_.end(), [](const auto& c) { return bool(c); });
  }

  // The full check: SHA-256 of each shard. The same pass takes the block sums. `pinned`: the known hashes of all shards.
  // Without them the receipt is bound to size and time of the files, and a new one prints the hashes it saw.
  void Verify(const std::string& receipt, std::span<const char* const> pinned = {}) {
    std::vector<std::string> ids;
    for (size_t i = 0; i < files_.size(); ++i)
      ids.push_back(!pinned.empty() ? pinned[i] : std::to_string(files_[i]->size) + "@" + files_[i]->changed);
    Need(pinned.empty() || pinned.size() == files_.size(), model_ + ": a hash for each shard is needed");
    const auto head = Receipt::Head(catalog_, ids);
    if (!receipt.empty()) {
      const auto why = receipt_.Load(receipt, head, catalog_.blocks);
      if (why.empty()) return;
      const int changed = pinned.empty() ? Receipt::Changed(receipt, catalog_, ids) : -1;
      Need(changed < 0, model_ + ": " + (changed < 0 ? "" : catalog_.shards[size_t(changed)].file) + " has the size and time of the "
           "receipt but another header: the file was changed. Download it again, or delete the receipt if the change is wanted: " + receipt);
      std::fprintf(stderr, "%s: hashing the shards: %s (%s)\n", model_.c_str(), why.c_str(), receipt.c_str());
    }
    receipt_.sums.assign(catalog_.blocks, 0);
    std::vector<std::string> seen(files_.size());
    Crew crew;
    for (size_t i = 0; i < files_.size(); ++i) crew.Start([&, i] { seen[i] = HashShard(int(i), pinned.empty() ? nullptr : pinned[i], crew); });
    crew.Join();
    if (pinned.empty())
      for (size_t i = 0; i < files_.size(); ++i)
        std::fprintf(stderr, "%s: SHA-256 of %s%s: %s\n", model_.c_str(), catalog_.shards[i].file.c_str(),
                     catalog_.shards[i].whole ? "" : " (header and loaded tensors only)", seen[i].c_str());
    if (!receipt.empty() && !receipt_.Store(receipt, head))
      std::fprintf(stderr, "%s: cannot write the load receipt %s: the next start hashes the shards again\n", model_.c_str(), receipt.c_str());
  }
  // Bytes [start, start+n) of a tensor. start is a block, and the range ends at a block or at the end of the tensor.
  void Read(const std::string& name, uint64_t start, void* dst, uint64_t n) const {
    const auto& e = catalog_.At(name);
    Need(start <= e.bytes && n <= e.bytes - start, model_ + ": tensor slice overrun");
    files_[size_t(e.shard)]->Read(e.at + start, dst, n);
    if (!Good(e, start, static_cast<const uint8_t*>(dst), n)) Damaged(name, e.shard);
  }
  bool Good(const Extent& e, uint64_t start, const uint8_t* p, uint64_t n) const {
    Need(start % kBlock == 0 && (n % kBlock == 0 || start + n == e.bytes), model_ + ": a checked read must cover whole blocks");
    for (uint64_t at = 0; at < n; at += kBlock)
      if (BlockSum(p + at, std::min(kBlock, n - at)) != receipt_.sums[e.block + (start + at) / kBlock]) return false;
    return true;
  }
  void ReadRaw(int shard, uint64_t at, void* dst, uint64_t n) const { files_[size_t(shard)]->Read(at, dst, n); }
  // False when the copy cannot be read or `give_up` says that the bytes came from the first disk meanwhile.
  template<class GiveUp> bool ReadCopy(int shard, uint64_t at, uint8_t* dst, uint64_t n, GiveUp give_up) const {
    for (uint64_t done = 0; done < n;) {
      if (give_up()) return false;
      const auto part = std::min<uint64_t>(n - done, 1 << 20);
      try {
        if (hooks.copy) hooks.copy();
        copies_[size_t(shard)]->Read(at + done, dst + done, part);
      } catch (const std::exception&) { DropMirror("cannot be read"); return false; }
      done += part;
    }
    return true;
  }
  void DropMirror(const char* why) const {
    if (mirror_ok_.exchange(false))
      std::fprintf(stderr, "%s: a shard copy in %s %s: reading one disk\n", model_.c_str(), mirror_.c_str(), why);
  }
  // A read of a copy has not returned for `seconds`. It cannot be cancelled, and its thread must end before the start goes on.
  void MirrorStalls(int seconds) const {
    mirror_ok_ = false;
    std::fprintf(stderr, "%s: the disk of the shard copies in %s has not answered for %d s. The weights come from the first "
                 "disk, but the start waits until it does. If it never does: stop the process and start without mirror=\n",
                 model_.c_str(), mirror_.c_str(), seconds);
    if (hooks.stall) hooks.stall(seconds);
  }
  [[noreturn]] void Damaged(const std::string& name, int shard) const {
    throw std::runtime_error(model_ + ": " + catalog_.shards[size_t(shard)].file + ", tensor " + name +
                             " differs from the verified checkpoint. The file is damaged: download it again");
  }
  CopyHooks hooks;

 private:
  // Even looking for a file can hang on a dead disk, so the watch for that starts first.
  void OpenCopies(const std::string& mirror) {
    std::mutex mutex;
    std::condition_variable changed;
    bool opened = false;
    std::thread watch([&] {
      std::unique_lock<std::mutex> lock(mutex);
      auto wait = hooks.stall_after;
      for (auto waited = wait; !changed.wait_for(lock, wait, [&] { return opened; }); waited += wait) {
        MirrorStalls(int(waited.count() / 1000));
        wait = 3 * hooks.stall_after;
      }
    });
    struct End {
      std::mutex& mutex;
      std::condition_variable& changed;
      bool& opened;
      std::thread& watch;
      ~End() {
        { const std::lock_guard<std::mutex> lock(mutex); opened = true; }
        changed.notify_all();
        watch.join();
      }
    } end{mutex, changed, opened, watch};
    if (hooks.copy) hooks.copy();
    for (size_t i = 0; i < files_.size(); ++i) {
      const auto& shard = catalog_.shards[i];
      if (!shard.whole) continue;
      const auto path = mirror + "/" + shard.file;
      if (access(path.c_str(), R_OK)) continue;
      try { copies_[i] = std::make_unique<File>(path); } catch (const std::exception&) {}
      if (copies_[i] && copies_[i]->size != files_[i]->size) copies_[i].reset();
      if (!copies_[i]) std::fprintf(stderr, "%s: %s is not a copy of the shard: not used\n", model_.c_str(), path.c_str());
    }
    if (std::none_of(copies_.begin(), copies_.end(), [](const auto& c) { return bool(c); }))
      std::fprintf(stderr, "%s: no usable shard copy in %s: reading one disk\n", model_.c_str(), mirror.c_str());
  }
  std::string HashShard(int shard, const char* wanted, Crew& crew) {
    const auto& file = *files_[size_t(shard)];
    const auto& info = catalog_.shards[size_t(shard)];
    Sha256 hash;
    std::vector<uint8_t> buffer(kBlock);
    uint64_t at = 0;
    const auto take = [&](uint64_t n) {
      file.Read(at, buffer.data(), n);
      hash.Update(buffer.data(), n);
      at += n;
    };
    const auto skip = [&](uint64_t to) {
      if (!info.whole) at = std::max(at, to);
      while (at < to && !crew.stop) take(std::min(kBlock, to - at));
    };
    // The header must be the one that the catalog was parsed from.
    Sha256 header;
    while (at < info.head_bytes) {
      const auto n = std::min(kBlock, info.head_bytes - at);
      take(n);
      header.Update(buffer.data(), n);
    }
    Need(header.HexDigest() == info.head_hash, model_ + ": the header of " + info.file + " changed during the load");
    for (const auto& item : catalog_.items) {
      const auto& e = item.extent;
      if (e.shard != shard) continue;
      skip(e.at);
      for (uint64_t start = 0; start < e.bytes; start += kBlock) {
        if (crew.stop) return "";
        const auto n = std::min(kBlock, e.bytes - start);
        take(n);
        receipt_.sums[e.block + start / kBlock] = BlockSum(buffer.data(), n);
      }
    }
    skip(info.whole ? file.size : at);
    if (crew.stop) return "";
    const auto digest = hash.HexDigest();
    Need(!wanted || digest == wanted, model_ + ": base shard mismatch: " + info.file + " is not the pinned file");
    return digest;
  }
  Catalog catalog_;
  std::string mirror_, model_;
  std::vector<std::unique_ptr<File>> files_, copies_;
  mutable std::atomic<bool> mirror_ok_{true};
  Receipt receipt_;
};

// One contiguous read: whole tensors, or one block of a large tensor.
struct Batch {
  int shard = 0;
  uint64_t at = 0, bytes = 0;
  uint32_t first = 0, count = 0;  // catalog items
  uint64_t start = 0;             // offset inside the only tensor
  uint32_t id = 0;                // free for the caller: the queue changes the order
};
inline constexpr uint64_t kBatchBytes = 16ull << 20;
template<class Wanted> std::vector<Batch> PlanBatches(const Catalog& catalog, Wanted wanted) {
  std::vector<Batch> out;
  bool open = false;
  for (uint32_t i = 0; i < catalog.items.size(); ++i) {
    const auto& e = catalog.items[i].extent;
    if (!wanted(catalog.items[i].name)) { open = false; continue; }
    if (e.bytes > kBlock) {
      for (uint64_t start = 0; start < e.bytes; start += kBlock)
        out.push_back({e.shard, e.at + start, std::min(kBlock, e.bytes - start), i, 1, start});
      open = false;
      continue;
    }
    if (open) {
      auto& b = out.back();
      if (b.shard == e.shard && b.at + b.bytes == e.at && b.bytes + e.bytes <= kBatchBytes) {
        b.bytes += e.bytes, ++b.count;
        continue;
      }
    }
    out.push_back({e.shard, e.at, e.bytes, i, 1, 0});
    open = true;
  }
  return out;
}

// Readers of the first disk take batches from the front, readers of the copies from the back. When the list is empty, the
// first disk also reads what a copy has not delivered yet. Claim() decides who delivers: exactly one reader per batch.
class Queue {
 public:
  Queue(std::vector<Batch> batches, const Source& source) : batches_(std::move(batches)), claimed_(batches_.size()), late_(batches_.size()) {
    // Shards with a copy come last, so both disks work until the end.
    std::stable_partition(batches_.begin(), batches_.end(), [&](const Batch& b) { return !source.Mirrored(b.shard); });
    back_ = batches_.size();
    while (copied_ < batches_.size() && !source.Mirrored(batches_[copied_].shard)) ++copied_;
  }
  size_t Size() const { return batches_.size(); }
  const Batch& operator[](size_t i) const { return batches_[i]; }
  static constexpr size_t kNone = ~size_t(0);
  size_t Front() {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (front_ < back_) return front_++;
    for (size_t i = back_; i < batches_.size(); ++i)
      if (!claimed_[i].load() && !late_[i]) { late_[i] = true; return i; }
    return kNone;
  }
  size_t Back() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return back_ > front_ && back_ > copied_ ? --back_ : kNone;
  }
  // A copy failed: the first disk must deliver this batch. True when no other reader is on it.
  bool Return(size_t i) {
    const std::lock_guard<std::mutex> lock(mutex_);
    return !claimed_[i].load() && !std::exchange(late_[i], true);
  }
  bool Claimed(size_t i) const { return claimed_[i].load(); }
  bool Claim(size_t i) { return !claimed_[i].exchange(true); }

 private:
  std::vector<Batch> batches_;
  std::deque<std::atomic<bool>> claimed_;
  std::vector<char> late_;
  std::mutex mutex_;
  size_t front_ = 0, back_ = 0, copied_ = 0;
};

// Runs deliver(worker, batch, bytes) once for each batch, with checked bytes. `buffer(worker, bytes)` gives that reader memory
// for a batch. Workers 0..threads-1 read the shards, the next `copy_threads` the copies. All arguments must outlive the crew.
template<class Buffer, class Deliver>
void ReadAll(const Source& source, Queue& queue, int threads, int copy_threads, Crew& crew, Buffer buffer, Deliver deliver) {
  const auto good = [&source](const Batch& b, const uint8_t* p) -> const Catalog::Item* {
    for (uint32_t i = b.first; i < b.first + b.count; ++i) {
      const auto& item = source.Tensors().items[i];
      const auto n = b.count == 1 ? std::min(b.bytes, item.extent.bytes - b.start) : item.extent.bytes;
      if (!source.Good(item.extent, b.start, p + (item.extent.at + b.start - b.at), n)) return &item;
    }
    return nullptr;
  };
  const auto first_disk = [&source, &queue, good, buffer, deliver](int worker, size_t i) {
    const auto& b = queue[i];
    uint8_t* p = buffer(worker, b.bytes);
    source.ReadRaw(b.shard, b.at, p, b.bytes);
    if (const auto* bad = good(b, p)) source.Damaged(bad->name, b.shard);
    if (queue.Claim(i)) deliver(worker, b, p);
  };
  for (int w = 0; w < threads; ++w)
    crew.Start([&crew, &queue, first_disk, buffer, w] {
      buffer(w, 0);
      for (size_t i; !crew.stop && (i = queue.Front()) != Queue::kNone;) first_disk(w, i);
    });
  if (!copy_threads) return;
  // Since when each copy reader waits for its disk, 0 when it does not. The last reader to end stops the watch.
  struct Watch {
    explicit Watch(int n) : since(size_t(n)), left(n) {}
    std::vector<std::atomic<int64_t>> since;
    int left;
    std::mutex mutex;
    std::condition_variable done;
  };
  const auto now = [] { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const auto watch = std::make_shared<Watch>(copy_threads);
  for (int w = threads; w < threads + copy_threads; ++w)
    crew.Start([&crew, &queue, &source, good, deliver, first_disk, buffer, watch, now, w, slot = size_t(w - threads)] {
      struct End {
        Watch& watch;
        ~End() { const std::lock_guard<std::mutex> lock(watch.mutex); if (!--watch.left) watch.done.notify_all(); }
      } end{*watch};
      buffer(w, 0);
      for (size_t i; !crew.stop && source.HasMirror() && (i = queue.Back()) != Queue::kNone;) {
        const auto& b = queue[i];
        uint8_t* p = buffer(w, b.bytes);
        const bool read = source.ReadCopy(b.shard, b.at, p, b.bytes, [&] {
          watch->since[slot] = now();
          return crew.stop || queue.Claimed(i);
        });
        watch->since[slot] = 0;
        if (read && !good(b, p)) {
          if (queue.Claim(i)) deliver(w, b, p);
          continue;
        }
        if (read) source.DropMirror("differs from the verified checkpoint");
        if (!crew.stop && queue.Return(i)) first_disk(w, i);
      }
    });
  crew.Start([&source, watch, now] {
    const int64_t limit = source.hooks.stall_after.count();
    int64_t next = limit;
    std::unique_lock<std::mutex> lock(watch->mutex);
    while (!watch->done.wait_for(lock, std::chrono::milliseconds(std::clamp<int64_t>(limit / 10, 1, 1000)), [&] { return !watch->left; })) {
      int64_t longest = 0;
      for (const auto& s : watch->since) if (const int64_t t = s) longest = std::max(longest, now() - t);
      if (longest < limit) next = limit;
      if (longest < next) continue;
      source.MirrorStalls(int(longest / 1000));
      next = longest + 3 * limit;
    }
  });
}
}  // namespace crucible::fast_load
