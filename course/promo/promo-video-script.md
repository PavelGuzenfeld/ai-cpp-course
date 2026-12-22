# Promo Video Script (~2 minutes)

## Opening (0:00 - 0:15)

[Screen: three video pipelines running on a Jetson Orin AGX, fps counter at 140]

"Three AI pipelines on one Jetson. One model runs on the dedicated AI
accelerator, to keep the GPU free. Sounds right. It is the slow setup."

## The Problem (0:15 - 0:35)

[Screen: same pipelines, one model moved to the GPU, fps counter at 514]

"We moved that model back to the busy GPU. Throughput went from 140 to 514
frames per second. The datasheet will not tell you that. You have to
measure it."

## The Approach (0:35 - 1:00)

[Screen: a stage, its hardware ceiling, and the measured time next to it]

"This course teaches performance-aware engineering for edge AI. First work out
how fast the hardware could go. Then measure where the time really goes. Then
fix what matters, and prove it helped."

## Python, C++ and CUDA (1:00 - 1:20)

[Show: `from fast_tracker_utils import preprocess_native`]

"You start from Python. No C++ needed. You move the slow parts to C++ and CUDA,
one at a time, and Python imports them like any other module."

## What You Get (1:20 - 1:45)

[Screen: course overview scrolling]

"Batteries included. 25 lessons, four assignments, a capstone project, and about
a thousand automated tests. Docker images for desktop and Jetson. And the
scripts behind every number you just saw, so you can run them on your own board."

[Screen: Orin AGX and Orin NX result tables]

## Close (1:45 - 2:00)

[Screen: before/after table, 140 fps and 514 fps]

"Stop guessing. Measure, then fix what matters."

[Title card: "Performance-aware Edge AI for AI/CV Developers — Enroll Now"]
