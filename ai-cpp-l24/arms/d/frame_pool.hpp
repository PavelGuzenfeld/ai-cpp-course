#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arm_d {

using SlotIndex = std::uint32_t;

/// A slot is written only between `acquire` and `publish`. After that it is read-only and returns to the
/// free list when its last reference is released.
class FramePool {
public:
    explicit FramePool(std::vector<std::span<std::byte>> memory)
        : memory_(std::move(memory)), slots_(memory_.size())
    {
        for (SlotIndex index = 0; index < memory_.size(); ++index) {
            free_.push_back(index);
        }
    }

    std::optional<SlotIndex> acquire()
    {
        std::unique_lock lock(mutex_);
        freed_.wait(lock, [&] { return closed_ || !free_.empty(); });
        if (closed_) {
            return std::nullopt;
        }
        auto const index = free_.front();
        free_.pop_front();
        slots_[index].state = State::filling;
        return index;
    }

    std::span<std::byte> ingest_target(SlotIndex index)
    {
        std::lock_guard lock(mutex_);
        require(index, State::filling, "pixel write outside ingest");
        return memory_[index];
    }

    void publish(SlotIndex index, unsigned references, double ready_s)
    {
        std::lock_guard lock(mutex_);
        require(index, State::filling, "publish");
        if (references == 0) {
            throw std::invalid_argument("a slot is published with at least one reference");
        }
        slots_[index] = {State::published, references, ready_s};
    }

    void discard(SlotIndex index)
    {
        std::lock_guard lock(mutex_);
        require(index, State::filling, "discard");
        make_free(index);
    }

    std::span<const std::byte> frame(SlotIndex index) const
    {
        std::lock_guard lock(mutex_);
        require(index, State::published, "read");
        return memory_[index];
    }

    double ready_s(SlotIndex index) const
    {
        std::lock_guard lock(mutex_);
        require(index, State::published, "ready time");
        return slots_[index].ready_s;
    }

    void release(SlotIndex index)
    {
        std::lock_guard lock(mutex_);
        require(index, State::published, "release");
        if (--slots_[index].references == 0) {
            make_free(index);
        }
    }

    void close()
    {
        std::lock_guard lock(mutex_);
        closed_ = true;
        freed_.notify_all();
    }

    std::size_t size() const
    {
        return memory_.size();
    }

    std::size_t free_slots() const
    {
        std::lock_guard lock(mutex_);
        return free_.size();
    }

private:
    enum class State { free, filling, published };

    struct Slot {
        State state = State::free;
        unsigned references = 0;
        double ready_s = 0;
    };

    void require(SlotIndex index, State state, char const* action) const
    {
        if (index >= slots_.size() || slots_[index].state != state) {
            throw std::logic_error(std::string(action) + " on slot " + std::to_string(index));
        }
    }

    void make_free(SlotIndex index)
    {
        slots_[index] = {};
        free_.push_back(index);
        freed_.notify_all();
    }

    std::vector<std::span<std::byte>> memory_;
    std::vector<Slot> slots_;
    std::deque<SlotIndex> free_;
    mutable std::mutex mutex_;
    std::condition_variable freed_;
    bool closed_ = false;
};

}
