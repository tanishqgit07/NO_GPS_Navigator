// Fixed-slot handle registry for the JNI bridge (PLAYBOOK 6.4). A handle is (generation << 16) | (slot + 1), so a
// null, stale or twice-destroyed handle is detected instead of dereferencing freed memory (JNI-05). Each slot has
// its own mutex: calls are expected from one sensor thread, but they are guarded anyway.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace abraxas {

template <class T, std::size_t N = 16>
class HandleRegistry {
 public:
  // Takes ownership of obj; returns 0 (and leaves ownership with the caller) when every slot is in use.
  std::int64_t add(T* obj) {
    std::lock_guard<std::mutex> g(reg_);
    for (std::size_t i = 0; i < N; ++i) {
      if (slots_[i].obj == nullptr) {
        slots_[i].obj = obj;
        return (static_cast<std::int64_t>(slots_[i].gen) << 16) | static_cast<std::int64_t>(i + 1);
      }
    }
    return 0;
  }

  // Locks the slot and returns the object, or nullptr for an invalid handle (lk stays unlocked then).
  T* acquire(std::int64_t h, std::unique_lock<std::mutex>& lk) {
    std::lock_guard<std::mutex> g(reg_);
    Slot* s = find(h);
    if (s == nullptr) return nullptr;
    lk = std::unique_lock<std::mutex>(s->m);
    return s->obj;
  }

  // Invalidates the handle and returns the object for deletion (nullptr if the handle was not valid).
  T* remove(std::int64_t h) {
    std::lock_guard<std::mutex> g(reg_);
    Slot* s = find(h);
    if (s == nullptr) return nullptr;
    std::lock_guard<std::mutex> sl(s->m);  // waits for an in-flight call on this engine
    T* obj = s->obj;
    s->obj = nullptr;
    s->gen = (s->gen + 1) & 0xFFFFFFu;
    if (s->gen == 0) s->gen = 1;
    return obj;
  }

 private:
  struct Slot {
    T* obj = nullptr;
    std::uint32_t gen = 1;
    std::mutex m;
  };
  Slot slots_[N];
  std::mutex reg_;

  Slot* find(std::int64_t h) {
    if (h <= 0) return nullptr;
    const std::int64_t idx = (h & 0xFFFF) - 1;
    const std::int64_t gen = h >> 16;
    if (idx < 0 || idx >= static_cast<std::int64_t>(N)) return nullptr;
    Slot& s = slots_[idx];
    if (s.obj == nullptr || static_cast<std::int64_t>(s.gen) != gen) return nullptr;
    return &s;
  }
};

}  // namespace abraxas
