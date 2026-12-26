---
title: "When the Planner Can't Pause the World: a ROS 2 Attitude Controller on Plain Windows, and Its Motion as Maya Keyframes"
tags: [ros, robotics, python, animation]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F277, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> In the [previous article](DEVTO_URL_16) a floating robot learned to point its body anywhere by moving only its arms. There was a catch: the simulated world stood still while the planner was thinking. This article takes that away. It covers stages 43 and 46–52 and failures F255–F256 and F267–F277. Code and records are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Short version

- **ROS 2 Jazzy runs natively on Windows 11** through Pixi and RoboStack. No WSL, no Linux machine. Earlier in this series I wrote that ROS 2 was on hold until I had better hardware. It turned out I did not need it.
- Planning one arm loop went from "pauses the world" to **0.71 s at most**, while the robot keeps moving.
- With orientation noise, a 50 ms delay and a wrong body mass all at once, the controller still reached and held **12 out of 12** targets.
- One run out of six needed 22 loops instead of 5. I changed the design so that **late commands no longer matter**, and later traced the gaps to shared memory inside the ROS 2 middleware.
- With planning made 12 times slower (**simulated**, not a real slow PC), it still reached and held 12 out of 12. I went looking for a speed problem and mostly found gaps in my prediction.
- The motion can be recorded to a single file and turned into **Maya keyframes**. That part has not run inside a real copy of Maya yet.

## The setup

```
simulator node (MuJoCo) ── /joint_states, /odom ──▶ attitude node
             ▲                                           ▲
             └────────── one arm loop at a time ─────────┘   /target_attitude
```

The simulator node runs MuJoCo in real time and publishes what a robot would. Its timer is set to 10 ms, but on my Windows PC about 73 messages per second actually go out, typically 16 ms apart; the simulation itself keeps real time. The attitude node measures, picks the next arm loop, sends it, waits for things to settle, and measures again. RViz2 shows both.

```powershell
pixi run ros2 launch ambac_sim attitude.launch.py
```

```powershell
pixi run ros2 topic pub --once /target_attitude geometry_msgs/msg/QuaternionStamped "{header: {frame_id: world}, quaternion: {z: 0.7071068, w: 0.7071068}}"
```

The second command asks for a 90° yaw. It takes about 20 s and 4 or 5 loops.

The robot is a humble mock-up: a box with two sticks. Still, you can watch the body creep round with every arm loop until it lines up with the green box, the target.

![Yaw by 90 degrees, recorded over ROS 2](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/figures/field/gifs/field48_ros_yaw90.gif)
*A run over real ROS 2 messages, at 2× speed. This is not the RViz2 window: it is the recorded file, described further down, drawn with MuJoCo.*

![The RViz2 window: roll 45, pitch 45 and yaw 90 degrees](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art17_rviz2_roll_pitch_yaw.gif)
*This one is the real RViz2 window, at 2× speed: three separate runs, shown side by side. The translucent green box is the target. They arrived in 8.8, 5.4 and 16.6 s, each with about 0.3° left.*

Before this, the same setup had one other job: driving tracked robots over steps in simulation. Moving the arm well raised the highest step a robot could climb from 17 cm to 24 cm (five starting positions per height, with one miss at 20 cm). It also exposed a mistake in an older stage of mine, where the arm had been passing *through* the step. **Watch your simulations, and measure clearances. Do not only read the success rate.**

## Making the planner fast enough

### Same answers, a quarter of the time

About 90 % of the computing time was in choosing the next loop. Three changes left the choice itself untouched:

| Change | Effect |
|---|---|
| Multiply quaternions directly instead of creating a SciPy `Rotation` at every step, and solve all the 3×3 systems of a path in one `np.linalg.solve` call | one path: 6.3 → 1.4 ms |
| Skip candidate pairs that cannot win, using the triangle inequality on rotation angles | two-loop look-ahead: 893 → 79 ms (with the 5° corridor) |

How do you know a speed-up changed nothing? I re-ran **all 168 runs** of the earlier study. Every arrival time and loop count was identical, and a typical run took 25 s to compute instead of 95 s.

### Plan the next loop while this one is running

A 27.8° target still took 1.40 times as long as with a paused world, because the robot waited for the planner after almost every short loop (F255). My limit was 1.25.

The fix is to predict where the current loop will end and plan the next one from there, in another thread. If the measured orientation is within 1° of the prediction, the plan is used at once. The last loop is still planned from a real measurement: predictions are off by about 0.3°, and the finish line is 0.5°. The ratio dropped to 1.12.

### Replace the optimiser that used no gradients

The faster arm motions from the previous article made planning slower, up to 5.2 s, and lost most of their advantage (F268). The slow part was the final fine adjustment: Nelder–Mead on up to 20 numbers.

Only three numbers have to match, the remaining rotation about x, y and z. That is a small underdetermined problem, which suits **Gauss–Newton with numerical derivatives**, taking the smallest change that works. The longest plan went from 5.2 s to 0.71 s, and the new motions became the default:

| 12 targets, planning time included | Time to arrive, median / max | Longest plan |
|---|---|---|
| Cones, old adjustment | 58.9 / 67.1 s | 2.36 s |
| Optimised loops, old adjustment | 53.7 / 62.8 s | 5.21 s |
| **Optimised loops, Gauss–Newton** | **49.7 / 56.7 s** | **0.71 s** |

## The run that took 22 loops (F267)

A 90° yaw normally takes 5 loops. Once, in one of my first six runs over ROS 2, it took **22 loops and 66.9 s**. It still arrived, so a pass/fail test would have hidden it.

At that point the attitude node was streaming joint angles every 10 ms. I tried to reproduce the odd run offline by changing only how often the commands got through:

| Commands arrive | Left after loops 1–4 | Loops |
|---|---|---|
| **The odd run** | 73.0 → 58.7 → 40.1 → 25.2° | 22 |
| every 10 ms (normal) | 68.9 → 49.8 → 27.9 → 8.8° | 5 |
| every 0.3 s | 71.5 → 53.9 → 37.3 → 18.1° | 13 |
| every 0.4 s | 74.2 → 61.7 → 44.4 → 30.2° | not there after 60 s |
| every 10 ms, all 0.4 s late | 68.9 → 49.8 → 28.0 → 10.2° | not there after 60 s |

The odd run sits between 0.3 s and 0.4 s. With gaps like that the arm **cuts the corners of its loop**, and the rotation comes from the area of the loop. A constant delay does not fit, because it leaves the first loop unchanged.

Then I tried to produce such gaps for real. In 21 runs, some with the node pinned to one CPU core next to eight busy processes, the longest gap was 0.18 s. So I removed the weakness first. The node now sends a **whole loop as one trajectory message**. The simulator follows it on its own clock and keeps reporting which trajectory it finished, and when. If no report comes, the same trajectory is sent again, and duplicates are ignored.

| 90° yaw over ROS 2 | Streaming angles | One message per loop |
|---|---|---|
| no gaps | 5 loops, 20.1 s | 5 loops, 20.9 s |
| commands get through only every 0.4 s | not there after 60 s (2 of 2) | **5 loops, 22.1–22.5 s (3 of 3)** |
| the first copy of every message is lost | — | 5 loops, 50.9 s |

If the *shape* of a motion matters, do not let the network draw it.

### Two days later: the clue was in the old log

The gaps were real. In the log of the odd run, all 20 intervals between loop starts were close to whole multiples of **0.341 s**. None of my other long runs showed such a beat.

That number led me to Fast DDS, the middleware under ROS 2. Its shared-memory port wakes the reader only if the port was empty before the new message. Otherwise the reader looks again by itself every 333 ms, which Windows' coarse clock stretches to about 341 ms. If the port never counts as empty again, the reader gets everything in batches, three times a second.

I forced that state on purpose, by changing one counter in the shared memory of a test-only setup:

| Streaming angles | Left after loops 1–4 | Loops | Beat |
|---|---|---|---|
| **the odd run** | 73.0 → 58.7 → 40.1 → 25.2° | 22 | 0.339 s |
| forced, attitude node's port | 73.1 → 58.1 → 39.4 → 22.6° | 13 | 0.341 s |
| forced, both ports | 74.2 → 55.7 → 40.8 → 26.0° | 18 | 0.339 s |
| not forced | 68.9 → 49.8 → 27.9 → 8.9° | 5 | none |

With one message per loop, the forced state costs almost nothing: 4 loops, 18.1 s. I have also stopped using shared memory. **What starts it naturally is still unknown.** 32 restarts did not trigger it, and a different fault that loses the wake-up would give the same beat.

## Noise, delay and a wrong body

Next came conditions closer to a real robot: 0.5°/s of leftover rotation, 0.2° of orientation noise, 0.02°/s of gyro noise, a 50 ms delay and a body 20 % lighter than the controller believes.

Every run arrived. One pass line failed: with noise, the robot stayed within 1° of the target for only 56 % of the time, and my line was 60 % (F270). The planner was throwing away good plans, because the noise alone made the measurement disagree with the prediction.

The fix is a simple complementary filter. Carry the previous orientation forward with the gyro, then correct only 10 % of the difference to the new measurement:

| 0.5°/s leftover rotation, 12 targets each | Within 1° (median) | Plans discarded per run (median) |
|---|---|---|
| Noise | 56 % | 22 |
| **Noise, smoothed** | **73 %** | **1** |
| Noise + delay + wrong mass, smoothed | 76 % | 1 |

Real gyros also have a constant bias. With 0.3°/s added, this filter dropped to 40 % within 1°. A small Kalman filter that estimates the bias as well brought it back to 75 %.

## Pretending to own a slow PC, and finding a different bug

If Maya and ROS 2 share one computer, planning will get slower. To test that, I replaced the stopwatch with a clock that charges for the amount of computation, and slowed it down to 12 times slower than my idle PC. The conditions were 0.5°/s of leftover rotation, plus noise and a gyro bias.

Some targets could no longer be held, and some were never reached. I blamed the slow planning, and there was indeed a bug: the time limit I had added did not work in the middle of an adjustment (F274). Fixing it did not help the worst target, though, and that target was about as bad at 3 times slower as at 12.

So I fed the simulator's true values into the prediction, one at a time, until the error disappeared. The larger problem was not the speed. It was **things missing from the prediction**, all related to the body drifting with its leftover rotation:

| What was missing | Fix | Before → after (12 targets) |
|---|---|---|
| The drift speed changes with the arm pose, and the joints lag slightly behind their commands (F275) | put both into the prediction | time within 1°, worst target, 12× slower (including the F274 fix): 38 → **67 %** |
| The body keeps drifting while it waits for a plan (F276) | fix the start time first and plan for the orientation at that time; hand the last 5° to the planner that holds the pose | targets reached, 12× slower: 11 → **12**; median time: 63.3 → **42.7 s** |
| The estimate of how far a loop strays from the straight path ignored the drift (F277) | include it, and favour loops that come back once the 5° limit is passed | largest deviation on a fast PC: 8.2 → **5.4°** |

*(Fixed one after another, each compared on targets that had not been used before.)*

F277 had been there **on the fast PC too**. I had included the drift when computing the angle left to the target, and forgotten it when computing the deviation from the path. Not everything improved: without leftover rotation, the largest deviation rose a little, from 5.2° to 5.8°, because the gyro bias is not yet well estimated during the first loops.

**When you fix a prediction, check every place that uses it.** The pretend slow PC made an old oversight big enough to see.

## From ROS 2 to Maya

The point of all this physics is motion that people can use, and animators work in tools like Maya. So the last step connects the two with one file:

```powershell
pixi run ros2 run ambac_sim record_motion recordings/yaw90.json
```

The recorder pairs `/joint_states` with `/odom` by time stamp and stores the robot's shapes next to its motion. A Maya plug-in, still in beta, reads the file, builds the robot from boxes, spheres and cylinders, and sets one key per frame. Maya needs neither ROS 2 nor MuJoCo.

Two details that would have gone wrong quietly:

- **Gimbal lock.** Maya keys three angles, not a quaternion, and a 90° pitch is exactly where the default rotation order breaks down. The importer looks at the whole motion, picks the safest of the six rotation orders, and never lets an angle jump by a full turn. In the 90° pitch recording the largest step between frames is 1.6°.
- **Thinning the data.** My first recorder skipped samples that came less than 10 ms after the last one. Real timers jitter, so it dropped about one good sample in five, and the motion was off by up to 6.5 mm (F271). Keeping everything brought that to 0.001 mm.

| Check | Result |
|---|---|
| Recording against the simulator's own RViz markers, over real ROS 2 | 0.001 mm at most |
| Imported motion against MuJoCo, on the frames | 0.001 mm at most |
| Imported motion *between* frames at 24 fps | 3.017 mm. My limit was 3 mm, so this is a miss (F272) |
| **Running inside a real copy of Maya** | **not done yet** |

The import was tested against a stand-in for Maya that I wrote myself, so it can share my misunderstandings. The plug-in has a self-test that compares the scene with positions MuJoCo computed, so the first run in real Maya will show whether I got it right.

## What failed

| No. | What happened | Lesson |
|---|---|---|
| F255 | small targets took 1.40× as long in real time | plan the next step while the current one runs |
| F256 | the node rebuilt its lookup table in the wrong folder | installed ROS 2 nodes run from a copy; do not locate data relative to the source file |
| F267 | 22 loops instead of 5, once: a shared-memory port handed over data only every 0.33 s (trigger unknown) | look at outliers that still pass, look at the *intervals* in the log, and send shapes instead of streams |
| F268 | "18 % faster" shrank to 7 % in real time | include the computing time when you compare planners |
| F269 | once, one of three nodes started together never got ready | nodes crash or hang while Fast DDS sets up its shared-memory ports; with UDP only, failures went from 6 to 0 in 120 starts. **The bug itself is avoided, not fixed** |
| F270 | noise made the planner discard good plans | smooth before you compare |
| F271 | thinning by time difference dropped good samples | thin on a fixed time grid, or not at all |
| F272 | straight lines between 24 fps keys miss fast arm turns by 3 mm | import at 60 fps when it matters (1.1 mm) |
| F273 | slow planning made the robot lose its pose | limit the planner by time, not by a number of steps |
| F274 | that time limit did not work in the middle of an adjustment | measure whether a limit really stops the work |
| F275 | on some targets, each holding loop ended about 0.7° away from its prediction | feed in true values one at a time until the error disappears |
| F276 | with planning 12× slower, one target was never reached | if you have to wait, plan for the state after the wait |
| F277 | a path limited to 5° strayed by 8° | when you fix a prediction, check every place that uses it |

## Limits, and what is next

- Everything is simulated. "Robust to noise" means robust to *my* noise. A constant gyro bias came later and works with a small Kalman filter. Drifting bias, joint friction and flexible joints are not included.
- I tried only one leftover rotation speed, 0.5°/s. In the RViz2 window I have now checked yaw, roll and pitch by 90°, all without leftover rotation.
- The slow PC was simulated. I have not tried a computer that is really slow, or Maya running at the same time.
- The bridge to Maya plays back a recording. It is not a live link, and on tracked robots the wheels and track links do not turn.
- Next: run the plug-in in real Maya, fix what breaks, and then get back to packaging.

If you run ROS 2 natively on Windows and have seen data arrive in batches about 0.33 s apart, I would really like to hear what triggered it.

## How AI was used

I use AI heavily and on purpose in this project: writing and running the simulations, checking results, and drafting this article. There are far more runs than I could do by hand. I choose the goals, make the decisions, look at the results, and take responsibility for what is published.

## References

- S. Macenski, T. Foote, B. Gerkey, C. Lalancette, W. Woodall, "Robot Operating System 2: Design, architecture, and uses in the wild," *Science Robotics*, 7(66), eabm6074, 2022.
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.
- RoboStack (ROS packages for conda and Pixi): https://robostack.github.io/
- Code and full records (Japanese): https://github.com/okamasaya/simulation_AMBAC (`ros2_ws/`, `docs/44_attitude_ros_node.md`, `docs/47_attitude_node_hold.md`, `docs/48_attitude_node_realtime.md`, `docs/49_ros2_to_maya.md`, `docs/50`–`docs/53`)
