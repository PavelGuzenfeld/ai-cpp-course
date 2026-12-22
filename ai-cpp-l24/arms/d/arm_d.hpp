#pragma once

#include "frame_pool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace arm_d {

enum class Mode { capacity, realtime };

enum class Engine { gpu, dla, cpu, pva };

inline constexpr std::array engines{Engine::gpu, Engine::dla, Engine::cpu, Engine::pva};

struct Stage {
    Engine engine;
    std::function<void(SlotIndex, std::span<const std::byte>)> run;
};

struct Pipeline {
    std::string name;
    std::vector<Stage> stages;
};

struct PlacementError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

inline constexpr int pva_flow_window = 11;

struct Placement {
    Engine p2 = Engine::dla;
    Engine p3 = Engine::gpu;

    std::string line() const
    {
        return std::string("placement P1=gpu P2=") + (p2 == Engine::gpu ? "gpu" : "dla") + (p3 == Engine::pva ? " P3=pva p3_window=" + std::to_string(pva_flow_window) : " P3=gpu");
    }
};

inline Placement placement_from_environment()
{
    Placement placement;
    auto const* p2 = std::getenv("D_PLACEMENT_P2");
    if (p2 && *p2 && std::string_view(p2) != "dla") {
        if (std::string_view(p2) != "gpu") {
            throw PlacementError(std::string("D_PLACEMENT_P2 must be dla or gpu, got ") + p2);
        }
        placement.p2 = Engine::gpu;
    }
    auto const* p3 = std::getenv("D_PLACEMENT_P3");
    if (p3 && *p3 && std::string_view(p3) != "gpu") {
        if (std::string_view(p3) != "pva") {
            throw PlacementError(std::string("D_PLACEMENT_P3 must be gpu or pva, got ") + p3);
        }
        placement.p3 = Engine::pva;
    }
    return placement;
}

/// On the GPU, resize and classify are one stage: a pipeline must move to a later engine at each stage.
inline std::vector<Stage> p2_stages(Placement placement, Stage resize, Stage classify, Stage scores)
{
    if (placement.p2 == Engine::dla) {
        return {std::move(resize), std::move(classify), std::move(scores)};
    }
    Stage fused{Engine::gpu, [resize = std::move(resize.run), classify = std::move(classify.run)](SlotIndex slot, std::span<const std::byte> frame) {
                    resize(slot, frame);
                    classify(slot, frame);
                }};
    return {std::move(fused), std::move(scores)};
}

/// `ingest` decodes the next source frame into the slot and returns the bytes it copied there: the one counted copy.
struct Arm {
    std::vector<Pipeline> pipelines;
    std::function<std::vector<std::span<std::byte>>(std::size_t slots)> allocate;
    std::function<std::size_t(std::span<std::byte>)> ingest;
    Placement placement{};
};

struct Timing {
    double frame_rate = 30;
    std::size_t queue_depth = 2;
    double first_frame_timeout_s = 300;
};

inline double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class CopyCounter {
public:
    virtual ~CopyCounter() = default;
    virtual void after_ingest(std::size_t bytes) = 0;
};

class Recorder final : public CopyCounter {
public:
    explicit Recorder(Mode mode) : mode_(mode) {}

    void track(std::vector<std::string> pipelines)
    {
        std::lock_guard lock(mutex_);
        names_ = std::move(pipelines);
        latencies_ms_.assign(names_.size(), {});
        drops_.assign(names_.size(), 0);
        finished_.assign(names_.size(), false);
    }

    void set_recording(bool recording)
    {
        std::lock_guard lock(mutex_);
        recording_ = recording;
    }

    void ingested(std::size_t bytes, std::span<const std::size_t> evicted_from)
    {
        std::lock_guard lock(mutex_);
        if (!recording_) {
            return;
        }
        ++frames_in_;
        ++ingest_copies_;
        ingest_bytes_ += bytes;
        for (auto const pipeline : evicted_from) {
            count_drop(pipeline);
        }
    }

    void dropped(std::size_t pipeline)
    {
        std::lock_guard lock(mutex_);
        if (recording_) {
            count_drop(pipeline);
        }
    }

    void finished(std::size_t pipeline, double latency_ms)
    {
        std::lock_guard lock(mutex_);
        finished_[pipeline] = true;
        if (recording_) {
            latencies_ms_[pipeline].push_back(latency_ms);
        }
    }

    void after_ingest(std::size_t bytes) override
    {
        std::lock_guard lock(mutex_);
        if (recording_) {
            ++after_ingest_copies_;
            after_ingest_bytes_ += bytes;
        }
    }

    bool every_pipeline_finished() const
    {
        std::lock_guard lock(mutex_);
        return std::ranges::all_of(finished_, [](bool finished) { return finished; });
    }

    void report(std::ostream& out) const
    {
        std::lock_guard lock(mutex_);
        char latency[32];
        for (std::size_t pipeline = 0; pipeline < names_.size(); ++pipeline) {
            for (auto const ms : latencies_ms_[pipeline]) {
                std::snprintf(latency, sizeof latency, "%.3f", ms);
                out << "frame pipeline=" << names_[pipeline] << " latency_ms=" << latency << '\n';
            }
        }
        out << "frames_in count=" << frames_in_ << '\n';
        out << "bytes_copied total=" << ingest_bytes_ + after_ingest_bytes_ << '\n';
        out << "copies ingest=" << ingest_copies_ << " after_ingest=" << after_ingest_copies_ << '\n';
        for (std::size_t pipeline = 0; pipeline < names_.size(); ++pipeline) {
            out << "drops pipeline=" << names_[pipeline] << " count=" << drops_[pipeline] << '\n';
        }
    }

private:
    void count_drop(std::size_t pipeline)
    {
        if (mode_ == Mode::realtime) {
            ++drops_[pipeline];
        }
    }

    Mode mode_;
    mutable std::mutex mutex_;
    bool recording_ = false;
    std::vector<std::string> names_;
    std::vector<std::vector<double>> latencies_ms_;
    std::vector<std::uint64_t> drops_;
    std::vector<bool> finished_;
    std::uint64_t frames_in_ = 0, ingest_copies_ = 0, ingest_bytes_ = 0, after_ingest_copies_ = 0, after_ingest_bytes_ = 0;
};

/// One engine's input: a bounded queue of slot indices per stage placed on it. Capacity mode blocks a push into a
/// full queue; real-time mode evicts the oldest index and hands it back so its reference can be released.
class Lane {
public:
    struct Pushed {
        bool accepted;
        std::optional<SlotIndex> evicted;
    };

    struct Item {
        std::size_t queue;
        SlotIndex slot;
    };

    Lane(Mode mode, std::size_t depth) : mode_(mode), depth_(depth) {}

    std::size_t add_queue()
    {
        std::lock_guard lock(mutex_);
        queues_.emplace_back();
        return queues_.size() - 1;
    }

    Pushed push(std::size_t queue, SlotIndex slot)
    {
        std::unique_lock lock(mutex_);
        auto& items = queues_[queue];
        if (mode_ == Mode::capacity) {
            changed_.wait(lock, [&] { return closed_ || items.size() < depth_; });
        }
        if (closed_) {
            return {false, std::nullopt};
        }
        std::optional<SlotIndex> evicted;
        if (items.size() == depth_) {
            evicted = items.front();
            items.pop_front();
        }
        items.push_back(slot);
        changed_.notify_all();
        return {true, evicted};
    }

    std::optional<Item> pop()
    {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return closed_ || std::ranges::any_of(queues_, [](auto const& q) { return !q.empty(); }); });
        if (closed_) {
            return std::nullopt;
        }
        for (std::size_t step = 0; step < queues_.size(); ++step) {
            auto const queue = (next_ + step) % queues_.size();
            if (!queues_[queue].empty()) {
                auto const slot = queues_[queue].front();
                queues_[queue].pop_front();
                next_ = queue + 1;
                changed_.notify_all();
                return Item{queue, slot};
            }
        }
        return std::nullopt;
    }

    void close()
    {
        std::lock_guard lock(mutex_);
        closed_ = true;
        changed_.notify_all();
    }

    std::vector<SlotIndex> drain()
    {
        std::lock_guard lock(mutex_);
        std::vector<SlotIndex> slots;
        for (auto& items : queues_) {
            slots.insert(slots.end(), items.begin(), items.end());
            items.clear();
        }
        return slots;
    }

private:
    Mode mode_;
    std::size_t depth_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::deque<SlotIndex>> queues_;
    std::size_t next_ = 0;
    bool closed_ = false;
};

/// Each queue and each engine's single worker can hold one distinct slot, and ingest fills one more, so with this
/// many slots ingest never waits on the pool and real-time drops happen only at the queues.
inline std::size_t pool_slots(std::vector<Pipeline> const& pipelines, std::size_t queue_depth)
{
    std::size_t stages = 0;
    for (auto const& pipeline : pipelines) {
        stages += pipeline.stages.size();
    }
    return stages * queue_depth + engines.size() + 1;
}

/// Stages of a pipeline must move to a later engine in `engines` order, so no worker ever waits on its own lane.
inline void validate(std::vector<Pipeline> const& pipelines)
{
    for (auto const& pipeline : pipelines) {
        if (pipeline.stages.empty()) {
            throw std::invalid_argument("pipeline " + pipeline.name + " has no stage");
        }
        for (std::size_t stage = 1; stage < pipeline.stages.size(); ++stage) {
            if (pipeline.stages[stage].engine <= pipeline.stages[stage - 1].engine) {
                throw std::invalid_argument("pipeline " + pipeline.name + " must move to a later engine at each stage");
            }
        }
    }
}

class Runner {
public:
    Runner(Arm arm, Mode mode, Timing timing, Recorder& recorder)
        : arm_(std::move(arm)), mode_(mode), timing_(timing), recorder_(recorder)
    {
        validate(arm_.pipelines);
        std::vector<std::string> names;
        for (auto const& pipeline : arm_.pipelines) {
            names.push_back(pipeline.name);
        }
        recorder_.track(std::move(names));
        for (std::size_t lane = 0; lane < engines.size(); ++lane) {
            lanes_.push_back(std::make_unique<Lane>(mode, timing.queue_depth));
            routes_.emplace_back();
        }
        for (std::size_t pipeline = 0; pipeline < arm_.pipelines.size(); ++pipeline) {
            auto& queues = queue_of_.emplace_back();
            for (std::size_t stage = 0; stage < arm_.pipelines[pipeline].stages.size(); ++stage) {
                auto const lane = lane_of(pipeline, stage);
                queues.push_back(lanes_[lane]->add_queue());
                routes_[lane].push_back({pipeline, stage});
            }
        }
        pool_ = std::make_unique<FramePool>(arm_.allocate(pool_slots(arm_.pipelines, timing.queue_depth)));
    }

    Runner(Runner const&) = delete;
    Runner& operator=(Runner const&) = delete;

    ~Runner()
    {
        stop();
    }

    void start()
    {
        for (std::size_t lane = 0; lane < lanes_.size(); ++lane) {
            workers_.emplace_back([this, lane] { work(lane); });
        }
        ingest_ = std::jthread([this](std::stop_token stop) { ingest(stop); });
    }

    enum class Wait { satisfied, timed_out, failed };

    Wait wait(double seconds, std::function<bool()> const& done) const
    {
        auto const deadline = now_s() + seconds;
        while (true) {
            if (error()) {
                return Wait::failed;
            }
            if (done()) {
                return Wait::satisfied;
            }
            if (now_s() >= deadline) {
                return Wait::timed_out;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    void stop()
    {
        if (stopped_) {
            return;
        }
        stopped_ = true;
        ingest_.request_stop();
        close();
        if (ingest_.joinable()) {
            ingest_.join();
        }
        workers_.clear();
        for (auto& lane : lanes_) {
            for (auto const slot : lane->drain()) {
                pool_->release(slot);
            }
        }
        if (pool_->free_slots() != pool_->size()) {
            fail(std::to_string(pool_->size() - pool_->free_slots()) + " slots still referenced at exit");
        }
    }

    std::optional<std::string> error() const
    {
        std::lock_guard lock(error_mutex_);
        return error_;
    }

private:
    struct Route {
        std::size_t pipeline;
        std::size_t stage;
    };

    std::size_t lane_of(std::size_t pipeline, std::size_t stage) const
    {
        return static_cast<std::size_t>(arm_.pipelines[pipeline].stages[stage].engine);
    }

    void fail(std::string message)
    {
        {
            std::lock_guard lock(error_mutex_);
            if (!error_) {
                error_ = std::move(message);
            }
        }
        close();
    }

    void close()
    {
        pool_->close();
        for (auto& lane : lanes_) {
            lane->close();
        }
    }

    std::optional<SlotIndex> enqueue(std::size_t pipeline, std::size_t stage, SlotIndex slot)
    {
        auto const pushed = lanes_[lane_of(pipeline, stage)]->push(queue_of_[pipeline][stage], slot);
        if (!pushed.accepted) {
            pool_->release(slot);
        }
        if (pushed.evicted) {
            pool_->release(*pushed.evicted);
        }
        return pushed.evicted;
    }

    void ingest(std::stop_token stop)
    {
        auto const start = now_s();
        for (std::uint64_t frame = 0; !stop.stop_requested(); ++frame) {
            if (mode_ == Mode::realtime) {
                std::this_thread::sleep_for(std::chrono::duration<double>(start + frame / timing_.frame_rate - now_s()));
            }
            auto const slot = pool_->acquire();
            if (!slot) {
                return;
            }
            std::size_t bytes = 0;
            try {
                bytes = arm_.ingest(pool_->ingest_target(*slot));
            } catch (std::exception const& error) {
                pool_->discard(*slot);
                fail(std::string("ingest: ") + error.what());
                return;
            }
            pool_->publish(*slot, static_cast<unsigned>(arm_.pipelines.size()), now_s());
            std::vector<std::size_t> evicted_from;
            for (std::size_t pipeline = 0; pipeline < arm_.pipelines.size(); ++pipeline) {
                if (enqueue(pipeline, 0, *slot)) {
                    evicted_from.push_back(pipeline);
                }
            }
            recorder_.ingested(bytes, evicted_from);
        }
    }

    void work(std::size_t lane)
    {
        while (auto const item = lanes_[lane]->pop()) {
            auto const [pipeline, stage] = routes_[lane][item->queue];
            auto const& stages = arm_.pipelines[pipeline].stages;
            try {
                stages[stage].run(item->slot, pool_->frame(item->slot));
            } catch (std::exception const& error) {
                pool_->release(item->slot);
                fail(arm_.pipelines[pipeline].name + ": " + error.what());
                return;
            }
            if (stage + 1 == stages.size()) {
                recorder_.finished(pipeline, (now_s() - pool_->ready_s(item->slot)) * 1000);
                pool_->release(item->slot);
            } else if (enqueue(pipeline, stage + 1, item->slot)) {
                recorder_.dropped(pipeline);
            }
        }
    }

    Arm arm_;
    Mode mode_;
    Timing timing_;
    Recorder& recorder_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    std::vector<std::vector<Route>> routes_;
    std::vector<std::vector<std::size_t>> queue_of_;
    std::unique_ptr<FramePool> pool_;
    std::vector<std::jthread> workers_;
    std::jthread ingest_;
    mutable std::mutex error_mutex_;
    std::optional<std::string> error_;
    bool stopped_ = false;
};

inline void touch(std::filesystem::path const& path)
{
    std::ofstream{path};
}

using ArmFactory = std::function<Arm(std::string const& clip, CopyCounter& copies)>;

/// The arm interface of the lesson README: MODE CLIP WARMUP_S MEASURE_S OUT_DIR, report on `out`.
inline int main(int argc, char** argv, ArmFactory const& make, Timing timing = {}, std::ostream& out = std::cout)
{
    if (argc != 6) {
        std::cerr << "usage: " << argv[0] << " MODE CLIP WARMUP_S MEASURE_S OUT_DIR\n";
        return 2;
    }
    std::string const mode_name = argv[1];
    if (mode_name != "capacity" && mode_name != "realtime") {
        std::cerr << "mode must be capacity or realtime, got " << mode_name << '\n';
        return 2;
    }
    auto const mode = mode_name == "capacity" ? Mode::capacity : Mode::realtime;
    std::filesystem::path const out_dir = argv[5];
    Recorder recorder(mode);
    std::string placement_line;
    try {
        auto const warmup_s = std::stod(argv[3]);
        auto const measure_s = std::stod(argv[4]);
        auto arm = make(argv[2], recorder);
        placement_line = arm.placement.line();
        Runner runner(std::move(arm), mode, timing, recorder);
        runner.start();
        auto const first = runner.wait(timing.first_frame_timeout_s, [&] { return recorder.every_pipeline_finished(); });
        if (first == Runner::Wait::timed_out) {
            throw std::runtime_error("no frame left every pipeline within " + std::to_string(timing.first_frame_timeout_s) + " s");
        }
        auto const never = [] { return false; };
        if (first == Runner::Wait::satisfied && runner.wait(warmup_s, never) == Runner::Wait::timed_out) {
            recorder.set_recording(true);
            touch(out_dir / "window_start");
            if (runner.wait(measure_s, never) == Runner::Wait::timed_out) {
                recorder.set_recording(false);
                touch(out_dir / "window_end");
            }
        }
        runner.stop();
        if (auto const error = runner.error()) {
            throw std::runtime_error(*error);
        }
    } catch (PlacementError const& error) {
        std::cerr << error.what() << '\n';
        return 2;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    out << placement_line << '\n';
    recorder.report(out);
    out.flush();
    return 0;
}

}
