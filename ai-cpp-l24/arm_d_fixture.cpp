#include "arm_d.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>

namespace {

constexpr std::size_t frame_bytes = 64 * 48 * 3 / 2;
constexpr double fixture_frame_rate = 1000;
constexpr auto decode_time = std::chrono::microseconds(500);

using arm_d::Engine;
using arm_d::SlotIndex;

/// Every byte of a fixture frame after its 8-byte id is the id's low byte, so a slot reused while still referenced
/// shows as a torn frame or as an id that goes backwards at a stage.
class FrameCheck {
public:
    void operator()(std::string const& stage, std::span<const std::byte> frame)
    {
        std::uint64_t id{};
        std::memcpy(&id, frame.data(), sizeof id);
        for (auto const byte : frame.subspan(sizeof id)) {
            if (byte != static_cast<std::byte>(id)) {
                throw std::runtime_error("frame " + std::to_string(id) + " torn at " + stage);
            }
        }
        std::lock_guard lock(mutex_);
        auto& last = last_[stage];
        if (id <= last && last != 0) {
            throw std::runtime_error("frame " + std::to_string(id) + " after " + std::to_string(last) + " at " + stage);
        }
        last = id;
    }

private:
    std::mutex mutex_;
    std::map<std::string, std::uint64_t> last_;
};

struct Fixture {
    std::string scenario;
    double stall_s;
    std::vector<std::vector<std::byte>> memory;
    std::uint64_t next_id = 1;
    FrameCheck check;
    std::atomic<int> dla_calls = 0;
    std::atomic<int> flow_calls = 0;
};

arm_d::Stage checked(std::shared_ptr<Fixture> const& fixture, Engine engine, std::string stage)
{
    return {engine, [fixture, stage](SlotIndex, std::span<const std::byte> frame) { fixture->check(stage, frame); }};
}

arm_d::Arm make_arm(std::shared_ptr<Fixture> const& fixture, arm_d::CopyCounter& copies)
{
    auto const& scenario = fixture->scenario;
    arm_d::Stage p1_post = checked(fixture, Engine::cpu, "P1 post");
    if (scenario == "copy_after_ingest") {
        p1_post.run = [fixture, &copies](SlotIndex, std::span<const std::byte> frame) {
            std::vector<std::byte> copy(frame.begin(), frame.end());
            copies.after_ingest(copy.size());
            fixture->check("P1 post", copy);
        };
    }
    arm_d::Stage p2_infer = checked(fixture, Engine::dla, "P2 infer");
    if (scenario == "slow_dla") {
        p2_infer.run = [fixture](SlotIndex, std::span<const std::byte> frame) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            fixture->check("P2 infer", frame);
        };
    }
    if (scenario == "stalled_dla") {
        p2_infer.run = [fixture](SlotIndex, std::span<const std::byte>) {
            if (++fixture->dla_calls > 1) {
                std::this_thread::sleep_for(std::chrono::duration<double>(fixture->stall_s));
            }
        };
    }
    auto const placement = arm_d::placement_from_environment();
    arm_d::Stage p3_flow = checked(fixture, placement.p3, "P3 flow");
    if (scenario == "failing_p3") {
        p3_flow.run = [fixture](SlotIndex, std::span<const std::byte>) {
            if (++fixture->flow_calls == 3) {
                throw std::runtime_error("flow failed");
            }
        };
    }
    auto p2_stages = std::vector{p2_infer, checked(fixture, Engine::cpu, "P2 post")};
    if (scenario != "stalled_dla") {
        p2_stages = arm_d::p2_stages(placement, checked(fixture, Engine::gpu, "P2 resize"), p2_infer, checked(fixture, Engine::cpu, "P2 post"));
    }
    std::vector<arm_d::Pipeline> pipelines{
        {"P1", {checked(fixture, scenario == "same_engine" ? Engine::cpu : Engine::gpu, "P1 infer"), p1_post}},
        {"P2", std::move(p2_stages)},
        {"P3", {p3_flow}},
    };
    return {
        std::move(pipelines),
        [fixture](std::size_t slots) {
            std::vector<std::span<std::byte>> spans;
            fixture->memory.assign(slots, std::vector<std::byte>(frame_bytes));
            for (auto& slot : fixture->memory) {
                spans.emplace_back(slot);
            }
            return spans;
        },
        [fixture](std::span<std::byte> slot) {
            std::this_thread::sleep_for(decode_time);
            if (fixture->scenario == "failing_ingest" && fixture->next_id == 5) {
                throw std::runtime_error("decoder failed");
            }
            auto const id = fixture->next_id++;
            std::memcpy(slot.data(), &id, sizeof id);
            std::memset(slot.data() + sizeof id, static_cast<int>(id & 0xff), slot.size() - sizeof id);
            return slot.size();
        },
        placement,
    };
}

}

int main(int argc, char** argv)
{
    auto const* scenario = std::getenv("ARM_D_FIXTURE");
    auto fixture = std::make_shared<Fixture>();
    fixture->scenario = scenario ? scenario : "instant";
    fixture->stall_s = argc == 6 ? std::atof(argv[3]) + std::atof(argv[4]) + 1 : 0;
    arm_d::Timing timing;
    timing.frame_rate = fixture_frame_rate;
    return arm_d::main(argc, argv, [&](std::string const&, arm_d::CopyCounter& copies) { return make_arm(fixture, copies); }, timing);
}
