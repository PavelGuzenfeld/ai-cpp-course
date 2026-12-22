"""Lesson 24 arm D off the board: the CPU core on a fixture backend, the pool and post-processing probes, the board script's guards."""

import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from test_arm_a import drops_of, lines_of

LESSON = Path(__file__).resolve().parent
ARM_DIR = LESSON / "arms" / "d"
FIXTURE = LESSON / "arm_d_fixture.cpp"
DRIVER = LESSON / "arm_bench.sh"
TABLE = LESSON / "arm_table.py"
BOARD_SCRIPT = LESSON / "arm_d_board.sh"
FIXTURE_FRAME_BYTES = 64 * 48 * 3 // 2
CXX = ["g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread", f"-I{ARM_DIR}", f"-I{LESSON / 'arms' / 'c'}"]
HANG_GUARD_S = 120

POOL_PROBE = r"""
#include "frame_pool.hpp"
#include <cstdio>
#include <vector>

int main()
{
    std::vector<std::byte> memory(4 * 8);
    std::vector<std::span<std::byte>> slots;
    for (int i = 0; i < 4; ++i) slots.emplace_back(memory.data() + 8 * i, 8);
    arm_d::FramePool pool(slots);
    auto const slot = *pool.acquire();
    std::printf("acquired %zu\n", pool.free_slots());
    pool.ingest_target(slot)[0] = std::byte{7};
    pool.publish(slot, 3, 1.5);
    try {
        pool.ingest_target(slot);
        std::printf("write after publish accepted\n");
    } catch (std::logic_error const& error) {
        std::printf("write after publish rejected: %s\n", error.what());
    }
    pool.release(slot);
    pool.release(slot);
    std::printf("two of three released %zu\n", pool.free_slots());
    pool.release(slot);
    std::printf("three of three released %zu\n", pool.free_slots());
    auto const filling = *pool.acquire();
    pool.discard(filling);
    std::printf("discarded %zu\n", pool.free_slots());
    std::vector<int> seen(4);
    for (int i = 0; i < 4; ++i) ++seen[*pool.acquire()];
    std::printf("each slot once %d\n", seen == std::vector<int>(4, 1));
    pool.close();
    std::printf("closed pool acquires %d\n", pool.acquire().has_value());
}
"""

LANE_PROBE = r"""
#include "arm_d.hpp"
#include <atomic>
#include <cstdio>

int main()
{
    arm_d::Lane realtime(arm_d::Mode::realtime, 2);
    auto const queue = realtime.add_queue();
    for (arm_d::SlotIndex slot = 1; slot <= 3; ++slot) {
        auto const pushed = realtime.push(queue, slot);
        std::printf("realtime push %u evicts %d\n", slot, pushed.evicted ? static_cast<int>(*pushed.evicted) : -1);
    }
    std::printf("realtime pops %u\n", realtime.pop()->slot);
    arm_d::Lane capacity(arm_d::Mode::capacity, 2);
    auto const full = capacity.add_queue();
    capacity.push(full, 1);
    capacity.push(full, 2);
    std::atomic<bool> pushing = false;
    arm_d::Lane::Pushed third{};
    std::thread producer([&] {
        pushing = true;
        third = capacity.push(full, 3);
    });
    while (!pushing) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    capacity.close();
    producer.join();
    std::printf("capacity push into a full queue accepted %d evicted %d\n", third.accepted, third.evicted.has_value());
    std::printf("capacity keeps %zu\n", capacity.drain().size());
}
"""

PLACEMENT_PROBE = r"""
#include "arm_d.hpp"
#include <cstdio>

namespace {

char const* name(arm_d::Engine engine)
{
    return engine == arm_d::Engine::gpu ? "gpu" : engine == arm_d::Engine::dla ? "dla" : "cpu";
}

}

int main()
{
    using arm_d::Engine;
    std::string trace;
    auto const stage = [&trace](Engine engine, char tag) {
        return arm_d::Stage{engine, [&trace, tag](arm_d::SlotIndex, std::span<const std::byte>) { trace += tag; }};
    };
    for (auto const p2 : {Engine::dla, Engine::gpu}) {
        trace.clear();
        auto const stages = arm_d::p2_stages(arm_d::Placement{p2}, stage(Engine::gpu, 'r'), stage(Engine::dla, 'c'), stage(Engine::cpu, 's'));
        for (auto const& each : stages) {
            std::printf("%s ", name(each.engine));
            each.run(0, {});
        }
        std::printf("ran %s\n", trace.c_str());
    }
    try {
        arm_d::placement_from_environment();
        std::printf("environment accepted\n");
    } catch (arm_d::PlacementError const& error) {
        std::printf("environment refused: %s\n", error.what());
    }
}
"""

POST_PROBE = r"""
#include "postprocess.hpp"
#include <cstdio>
#include <string>
#include <vector>

int main(int, char** argv)
{
    if (std::string(argv[1]) == "softmax") {
        std::vector<float> logits, scores;
        float value{};
        while (std::scanf("%f", &value) == 1) logits.push_back(value);
        scores.resize(logits.size());
        auto const best = arm_d::softmax_argmax(logits, scores);
        std::printf("%zu", best);
        for (auto score : scores) std::printf(" %.9g", score);
        std::printf("\n");
        return 0;
    }
    float iou{};
    std::size_t max_boxes{};
    if (std::scanf("%f %zu", &iou, &max_boxes) != 2) return 2;
    std::vector<yolov8::Detection> boxes;
    yolov8::Detection box{};
    while (std::scanf("%u %f %f %f %f %f", &box.class_id, &box.confidence, &box.left, &box.top, &box.width, &box.height) == 6) boxes.push_back(box);
    for (auto const& kept : arm_d::suppress(boxes, iou, max_boxes)) std::printf("%u %.9g\n", kept.class_id, kept.confidence);
}
"""


def build(tmp_path_factory, name, source):
    directory = tmp_path_factory.mktemp(name)
    path = directory / f"{name}.cpp"
    path.write_text(source)
    binary = directory / name
    subprocess.run([*CXX, str(path), "-o", str(binary)], check=True)
    return binary


@pytest.fixture(scope="module")
def fixture_arm(tmp_path_factory):
    return build(tmp_path_factory, "arm_d_fixture", FIXTURE.read_text())


@pytest.fixture(scope="module")
def pool_probe(tmp_path_factory):
    return build(tmp_path_factory, "pool_probe", POOL_PROBE)


@pytest.fixture(scope="module")
def lane_probe(tmp_path_factory):
    return build(tmp_path_factory, "lane_probe", LANE_PROBE)


@pytest.fixture(scope="module")
def placement_probe(tmp_path_factory):
    return build(tmp_path_factory, "placement_probe", PLACEMENT_PROBE)


@pytest.fixture(scope="module")
def post_probe(tmp_path_factory):
    return build(tmp_path_factory, "post_probe", POST_PROBE)


def run_fixture(binary, tmp_path, mode, scenario="instant", warmup_s="0.3", measure_s="0.3", **extra_env):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    env = {key: value for key, value in os.environ.items() if key not in ("D_PLACEMENT_P2", "D_PLACEMENT_P3")} | {"ARM_D_FIXTURE": scenario} | extra_env
    result = subprocess.run(
        [str(binary), mode, "clip.mp4", warmup_s, measure_s, str(out_dir)], capture_output=True, text=True, env=env, timeout=HANG_GUARD_S
    )
    return result, out_dir


def single(output, pattern):
    matches = re.findall(pattern, output, re.MULTILINE)
    assert len(matches) == 1, f"{pattern} in {output[-500:]}"
    return matches[0]


def counters(output):
    frames_in = int(single(output, r"^frames_in count=(\d+)$"))
    bytes_copied = int(single(output, r"^bytes_copied total=(\d+)$"))
    ingest, after_ingest = map(int, single(output, r"^copies ingest=(\d+) after_ingest=(\d+)$"))
    return frames_in, bytes_copied, ingest, after_ingest


def test_entry_prints_every_interface_line_for_each_pipeline(fixture_arm, tmp_path):
    result, out_dir = run_fixture(fixture_arm, tmp_path, "capacity")
    assert result.returncode == 0, result.stderr
    for pipeline in ("P1", "P2", "P3"):
        assert lines_of(result.stdout, f"frame pipeline={pipeline} latency_ms=")
        assert f"drops pipeline={pipeline} count=" in result.stdout
    assert (out_dir / "window_start").exists() and (out_dir / "window_end").exists()


@pytest.mark.parametrize("mode", ["capacity", "realtime"])
def test_each_frame_costs_exactly_one_ingest_copy_and_no_pixel_copy_after_it(fixture_arm, tmp_path, mode):
    result, _ = run_fixture(fixture_arm, tmp_path, mode)
    assert result.returncode == 0, result.stderr
    frames_in, bytes_copied, ingest, after_ingest = counters(result.stdout)
    assert frames_in > 0
    assert (ingest, after_ingest) == (frames_in, 0)
    assert bytes_copied == frames_in * FIXTURE_FRAME_BYTES


def test_a_stage_that_copies_its_frame_after_ingest_shows_in_the_counter(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "capacity", scenario="copy_after_ingest")
    assert result.returncode == 0, result.stderr
    frames_in, bytes_copied, ingest, after_ingest = counters(result.stdout)
    assert after_ingest > 0
    assert bytes_copied == (frames_in + after_ingest) * FIXTURE_FRAME_BYTES


def test_capacity_mode_never_drops_even_when_a_lane_is_slow(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "capacity", scenario="slow_dla")
    assert result.returncode == 0, result.stderr
    assert drops_of(result.stdout) == {"P1": 0, "P2": 0, "P3": 0}


def test_realtime_stalled_lane_drops_its_oldest_frame_once_per_new_frame_and_ingest_keeps_going(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "realtime", scenario="stalled_dla")
    assert result.returncode == 0, result.stderr
    frames_in, _, _, _ = counters(result.stdout)
    assert frames_in > 0
    assert drops_of(result.stdout)["P2"] == frames_in
    assert not lines_of(result.stdout, "frame pipeline=P2 ")


def test_a_pipeline_that_stays_on_one_engine_between_stages_is_rejected(fixture_arm, tmp_path):
    result, out_dir = run_fixture(fixture_arm, tmp_path, "capacity", scenario="same_engine")
    assert result.returncode == 1
    assert "pipeline P1 must move to a later engine at each stage" in result.stderr
    assert not (out_dir / "window_start").exists()


def test_a_failing_stage_exits_non_zero_without_closing_the_window(fixture_arm, tmp_path):
    result, out_dir = run_fixture(fixture_arm, tmp_path, "capacity", scenario="failing_p3")
    assert result.returncode == 1
    assert "P3: flow failed" in result.stderr
    assert not (out_dir / "window_end").exists()


def test_a_failing_ingest_exits_non_zero(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "realtime", scenario="failing_ingest")
    assert result.returncode == 1
    assert "ingest: decoder failed" in result.stderr


def test_an_unknown_mode_is_refused(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "batch")
    assert result.returncode == 2
    assert "mode must be capacity or realtime, got batch" in result.stderr


def test_pool_frees_a_slot_only_at_its_last_release_and_forbids_writes_after_publish(pool_probe):
    output = subprocess.run([str(pool_probe)], capture_output=True, text=True, check=True).stdout.splitlines()
    assert output == [
        "acquired 3",
        "write after publish rejected: pixel write outside ingest on slot 0",
        "two of three released 3",
        "three of three released 4",
        "discarded 4",
        "each slot once 1",
        "closed pool acquires 0",
    ]


def test_full_realtime_queue_evicts_its_oldest_index_and_full_capacity_queue_holds_the_producer(lane_probe):
    output = subprocess.run([str(lane_probe)], capture_output=True, text=True, check=True, timeout=HANG_GUARD_S).stdout.splitlines()
    assert output == [
        "realtime push 1 evicts -1",
        "realtime push 2 evicts -1",
        "realtime push 3 evicts 1",
        "realtime pops 2",
        "capacity push into a full queue accepted 0 evicted 0",
        "capacity keeps 2",
    ]


def suppress(probe, iou, max_boxes, boxes):
    text = f"{iou} {max_boxes}\n" + "".join(" ".join(map(str, box)) + "\n" for box in boxes)
    result = subprocess.run([str(probe), "nms"], input=text, capture_output=True, text=True, check=True)
    return [(int(cls), float(conf)) for cls, conf in (line.split() for line in result.stdout.splitlines())]


def test_same_class_box_overlapping_above_the_iou_limit_is_suppressed(post_probe):
    boxes = [(0, 0.5, 0, 0, 10, 10), (0, 0.75, 0, 0, 10, 8)]
    assert suppress(post_probe, 0.7, 300, boxes) == [(0, 0.75)]


def test_box_overlapping_exactly_at_the_iou_limit_is_kept(post_probe):
    boxes = [(0, 0.75, 0, 0, 10, 10), (0, 0.5, 0, 0, 10, 7)]
    assert suppress(post_probe, 0.7, 300, boxes) == [(0, 0.75), (0, 0.5)]


def test_overlapping_boxes_of_different_classes_are_both_kept(post_probe):
    boxes = [(1, 0.5, 0, 0, 10, 10), (2, 0.75, 0, 0, 10, 10)]
    assert suppress(post_probe, 0.7, 300, boxes) == [(2, 0.75), (1, 0.5)]


def test_suppression_keeps_at_most_max_boxes_highest_score_first(post_probe):
    boxes = [(0, 0.25 + i / 64, 20 * i, 0, 10, 10) for i in range(4)]
    assert suppress(post_probe, 0.7, 2, boxes) == [(0, 0.25 + 3 / 64), (0, 0.25 + 2 / 64)]


def test_softmax_scores_sum_to_one_and_argmax_names_the_largest_logit(post_probe):
    result = subprocess.run([str(post_probe), "softmax"], input="0 2 0 1", capture_output=True, text=True, check=True)
    best, *scores = result.stdout.split()
    assert int(best) == 1
    assert float(scores[0]) == float(scores[2])
    assert sum(map(float, scores)) == pytest.approx(1, abs=1e-6), "float32 sum of four terms"


def stat_file(path):
    path.write_text("cpu 0 0 0 1000000 0 0 0 0 0 0\n")


@pytest.mark.parametrize("mode", ["capacity", "realtime"])
def test_driver_runs_arm_d_through_its_run_script_and_the_table_reads_the_log(fixture_arm, tmp_path, mode):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    stat_file(tmp_path / "stat")
    env = {
        "PATH": "/usr/bin:/bin", "WORK": str(tmp_path / "work"), "ARM": "d", "MODE": mode, "CLIP": str(clip),
        "WARMUP_S": "0.3", "MEASURE_S": "0.3", "REPEATS": "1", "MAX_LOAD": "100000", "PROC_STAT": str(tmp_path / "stat"),
        "CLK_TCK": "100", "WINDOW_WAIT_S": "60", "ARM_D_BIN": str(fixture_arm), "ARM_D_FIXTURE": "instant",
    }
    subprocess.run(["bash", str(DRIVER)], env=env, check=True, capture_output=True, timeout=HANG_GUARD_S)
    log = tmp_path / "work" / "arm.log"
    assert "NOT_RUN" not in log.read_text()
    table = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True)
    assert table.returncode == 0, table.stderr
    assert f"### {mode}" in table.stdout
    assert "| d | all |" in table.stdout


def test_run_script_is_executable():
    assert (ARM_DIR / "run").stat().st_mode & stat.S_IXUSR


def test_run_script_names_the_missing_binary():
    result = subprocess.run([str(ARM_DIR / "run")], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert result.returncode != 0
    assert "ARM_D_BIN" in result.stderr


def board(tmp_path, load, **overrides):
    loadavg = tmp_path / "loadavg"
    loadavg.write_text(f"{load} 0.50 0.50 1/100 1234\n")
    env = {"PATH": "/usr/bin:/bin", "LOADAVG": str(loadavg), "CLIP": "/c.mp4", "YOLO_ENGINE": "/y.engine", "RESNET_ENGINE": "/r.engine"} | overrides
    return subprocess.run([str(BOARD_SCRIPT)], env=env, capture_output=True, text=True)


def test_board_script_refuses_to_start_at_a_load_of_one(tmp_path):
    result = board(tmp_path, "1.00")
    assert result.returncode != 0
    assert "load 1.00 is not below 1.0" in result.stderr


def test_board_script_names_a_missing_nvbufsurface_header_before_building(tmp_path):
    result = board(tmp_path, "0.50", NVBUFSURFACE_INCLUDE="/no/nvbuf/include")
    assert result.returncode != 0
    assert "missing: test -f /no/nvbuf/include/nvbufsurface.h" in result.stderr


def test_board_script_passes_the_load_check_just_below_one(tmp_path):
    result = board(tmp_path, "0.99")
    assert "is not below" not in result.stderr
    assert "missing:" in result.stderr


def test_board_script_is_executable():
    assert BOARD_SCRIPT.stat().st_mode & stat.S_IXUSR


DEFAULT_PLACEMENT_LINE = "placement P1=gpu P2=dla P3=gpu"


def test_default_placement_is_logged(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "capacity")
    assert result.returncode == 0, result.stderr
    assert single(result.stdout, r"^(placement .*)$") == DEFAULT_PLACEMENT_LINE


def test_p2_on_the_gpu_is_logged_and_still_finishes_frames(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "capacity", D_PLACEMENT_P2="gpu")
    assert result.returncode == 0, result.stderr
    assert single(result.stdout, r"^(placement .*)$") == "placement P1=gpu P2=gpu P3=gpu"
    assert lines_of(result.stdout, "frame pipeline=P2 latency_ms=")


@pytest.mark.parametrize("value", ["npu", "GPU", "dla,gpu"])
def test_an_unknown_p2_placement_exits_2_naming_the_variable_and_value_before_any_window(fixture_arm, tmp_path, value):
    result, out_dir = run_fixture(fixture_arm, tmp_path, "capacity", D_PLACEMENT_P2=value)
    assert result.returncode == 2
    assert f"D_PLACEMENT_P2 must be dla or gpu, got {value}" in result.stderr
    assert not (out_dir / "window_start").exists()


@pytest.mark.parametrize("value", ["", "gpu"])
def test_p3_unset_empty_or_gpu_is_the_default_placement_line(fixture_arm, tmp_path, value):
    result, _ = run_fixture(fixture_arm, tmp_path, "capacity", D_PLACEMENT_P3=value)
    assert result.returncode == 0, result.stderr
    assert single(result.stdout, r"^(placement .*)$") == DEFAULT_PLACEMENT_LINE


def test_p3_on_pva_is_logged_with_its_window_and_the_pva_lane_still_finishes_frames(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "capacity", D_PLACEMENT_P3="pva")
    assert result.returncode == 0, result.stderr
    assert single(result.stdout, r"^(placement .*)$") == "placement P1=gpu P2=dla P3=pva p3_window=11"
    assert lines_of(result.stdout, "frame pipeline=P3 latency_ms=")


def test_p2_on_the_gpu_and_p3_on_pva_are_both_logged(fixture_arm, tmp_path):
    result, _ = run_fixture(fixture_arm, tmp_path, "realtime", D_PLACEMENT_P2="gpu", D_PLACEMENT_P3="pva")
    assert result.returncode == 0, result.stderr
    assert single(result.stdout, r"^(placement .*)$") == "placement P1=gpu P2=gpu P3=pva p3_window=11"


@pytest.mark.parametrize("value", ["npu", "PVA", "gpu,pva"])
def test_an_unknown_p3_placement_exits_2_naming_the_variable_and_value_before_any_window(fixture_arm, tmp_path, value):
    result, out_dir = run_fixture(fixture_arm, tmp_path, "capacity", D_PLACEMENT_P3=value)
    assert result.returncode == 2
    assert f"D_PLACEMENT_P3 must be gpu or pva, got {value}" in result.stderr
    assert not (out_dir / "window_start").exists()


def test_board_script_refuses_an_unknown_p3_placement_with_exit_2(tmp_path):
    result = board(tmp_path, "0.50", D_PLACEMENT_P3="dla")
    assert result.returncode == 2
    assert "D_PLACEMENT_P3 must be gpu or pva, got dla" in result.stderr


def test_default_p2_chain_is_resize_dla_classify_cpu_scores_and_the_gpu_chain_fuses_resize_and_classify(placement_probe):
    result = subprocess.run([str(placement_probe)], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert result.stdout.splitlines() == ["gpu dla cpu ran rcs", "gpu cpu ran rcs", "environment accepted"]


def test_the_environment_reader_refuses_an_unknown_value(placement_probe):
    result = subprocess.run([str(placement_probe)], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "D_PLACEMENT_P2": "pva"})
    assert result.stdout.splitlines()[-1] == "environment refused: D_PLACEMENT_P2 must be dla or gpu, got pva"


def test_board_script_refuses_an_unknown_placement_with_exit_2(tmp_path):
    result = board(tmp_path, "0.50", D_PLACEMENT_P2="npu")
    assert result.returncode == 2
    assert "D_PLACEMENT_P2 must be dla or gpu, got npu" in result.stderr


def test_board_script_names_the_missing_gpu_engine_for_p2_on_the_gpu(tmp_path):
    result = board(tmp_path, "0.50", D_PLACEMENT_P2="gpu")
    assert result.returncode == 2
    assert "RESNET_GPU_ENGINE" in result.stderr
