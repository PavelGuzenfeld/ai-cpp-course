"""Lesson 24 clip build through the driver: fake curl and docker on PATH, no network, no ffmpeg, no timing thresholds."""

import hashlib
import os
import re
import subprocess
from pathlib import Path

LESSON = Path(__file__).resolve().parent
DRIVER = LESSON / "arm_bench.sh"
PAYLOAD = b"fixture bytes"
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()
FIRST_SHA = "a497af7a6e905ae265fdc2dffd607eaa64a143ebd935137039a4e115bde0e01e"
SECOND_SHA = "764b084a3f92c97f7bfc174da587132f80a23d7dbc677d84ca2edbd98ba34542"
FIRST_URL = "https://upload.wikimedia.org/wikipedia/commons/d/d2/DiagonalCrosswalkYongeDundas.webm"
SECOND_URL = "https://upload.wikimedia.org/wikipedia/commons/5/58/Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm"
NORMALISE = "scale=1920:1080,setsar=1,fps=30,format=yuv420p"


def executable(path, body):
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


def build_clip(tmp_path, **overrides):
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    executable(fakes / "curl", 'printf "%s\\n" "$@" >>"$CURL_CALLS"\n'
               'while [ $# -gt 0 ]; do [ "$1" = -o ] && printf "fixture bytes" >"$2"; shift; done\n')
    executable(fakes / "docker", 'printf "%s\\n" "$@" >"$DOCKER_CALL"\n')
    env = {
        "PATH": f"{fakes}:{os.environ['PATH']}", "ARM": "a", "MODE": "capacity", "REPEATS": "0",
        "WORK": str(tmp_path / "work"), "CURL_CALLS": str(tmp_path / "curl.calls"), "DOCKER_CALL": str(tmp_path / "docker.call"),
        "CLIP_A_SHA256": PAYLOAD_SHA, "CLIP_B_SHA256": PAYLOAD_SHA,
    } | overrides
    result = subprocess.run([str(DRIVER)], env=env, capture_output=True, text=True)
    docker = tmp_path / "docker.call"
    return result, docker.read_text().split("\n") if docker.exists() else None


def graph(docker_args):
    return docker_args[docker_args.index("-filter_complex") + 1]


def test_clip_is_the_two_sources_concatenated_each_normalised_before_the_concat(tmp_path):
    result, args = build_clip(tmp_path)
    assert result.returncode == 0, result.stderr
    inputs = [args[i + 1] for i, a in enumerate(args) if a == "-i"]
    assert inputs == ["/in/first.webm", "/in/second.webm"]
    assert graph(args) == (
        f"[0:v]{NORMALISE}[a];[1:v]{NORMALISE}[b];[a][b]concat=n=2:v=1:a=0[v]"
    )
    assert args[args.index("-map") + 1] == "[v]"


def test_clip_is_cut_at_118_seconds_and_never_looped(tmp_path):
    _, args = build_clip(tmp_path)
    assert args[args.index("-t") + 1] == "118"
    assert "-stream_loop" not in args
    assert "-stream_loop" not in DRIVER.read_text()


def test_each_source_is_fetched_from_its_direct_commons_url_with_a_user_agent(tmp_path):
    build_clip(tmp_path)
    calls = (tmp_path / "curl.calls").read_text().split("\n")
    assert FIRST_URL in calls and SECOND_URL in calls
    assert calls.count("-A") == 2


def test_default_pins_are_the_hashes_of_the_two_sources():
    text = DRIVER.read_text()
    assert re.search(rf"CLIP_A_SHA256=\$\{{CLIP_A_SHA256:-{FIRST_SHA}\}}", text)
    assert re.search(rf"CLIP_B_SHA256=\$\{{CLIP_B_SHA256:-{SECOND_SHA}\}}", text)


def test_a_source_that_does_not_match_its_pin_stops_the_build_before_ffmpeg(tmp_path):
    result, args = build_clip(tmp_path, CLIP_B_SHA256="0" * 64)
    assert result.returncode != 0
    assert "sha256 mismatch" in result.stderr and SECOND_URL in result.stderr
    assert args is None


def test_an_existing_clip_is_used_as_is_without_fetching(tmp_path):
    clip = tmp_path / "mine.mp4"
    clip.write_bytes(b"x")
    result, args = build_clip(tmp_path, CLIP=str(clip))
    assert result.returncode == 0, result.stderr
    assert args is None
    assert not (tmp_path / "curl.calls").exists()
