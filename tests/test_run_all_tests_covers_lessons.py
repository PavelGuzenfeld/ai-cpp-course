import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = (REPO_ROOT / "tests" / "run_all_tests.sh").read_text()


def lesson_directories():
    return sorted(p.name for p in REPO_ROOT.glob("ai-cpp-l*") if p.is_dir())


def test_every_lesson_directory_is_named_by_the_runner():
    named = set(re.findall(r"ai-cpp-l\d+j?", SCRIPT))
    assert sorted(set(lesson_directories()) - named) == []


def test_l12_lane_rejects_dirty_code_and_accepts_clean_code():
    assert "clang-tidy" in SCRIPT
    assert re.search(r"\$tidy\" dirty_code\.cpp", SCRIPT)
    assert re.search(r"\$tidy\" clean_code\.cpp", SCRIPT)


def test_l7_lane_requires_the_cuda_kernel_wherever_nvcc_exists():
    l7_lane = re.search(r'run_test "L7 GPU" \\\n\s*"(.*)"', SCRIPT).group(1)
    assert "REQUIRE_CUDA_KERNEL=\\$(command -v nvcc" in l7_lane
    assert "echo 1 || echo 0" in l7_lane


def test_course_image_installs_strace():
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    assert re.search(r"^\s+.*\bstrace\b", dockerfile, re.MULTILINE)
