---
title: "Pointing a Floating Robot Anywhere Using Only Its Arms: Loops, Look-Ahead and a 5° Corridor (MuJoCo, Python)"
tags: [robotics, python, simulation, algorithms]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F273, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> The AMBAC series continues ([entry article](DEVTO_URL_01)). Early on I showed that moving the limbs *in a loop* turns a floating body, even though its angular momentum stays zero. That was a fixed motion, and I just watched where the body ended up. This time it is the other way round: **I give a target orientation, and the robot has to find the arm motions that get it there.** This covers stages 40–42, 44 and 45, and failures F249–F254 and F257–F266. Code and records are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## What I wanted to know

Picture a human-sized robot floating in space: a 60 kg body with 4 kg, 0.7 m arms. No thrusters, no reaction wheels. Can it point its body in **any** direction in 3D by moving only its arms, and hold that direction?

Short answers first, all in simulation:

- **Yes, even with one two-axis arm.** 24 out of 24 random targets (28–179° away) were reached to within 0.5°. The median time was 54 s.
- **Moving both arms at the same time nearly halves the time** (two arms: median 65 → 34 s).
- The body wanders on the way, up to 65° away from the direct turn. **Limiting that to 5° raises the time to 55 s.** Better-shaped arm motions bring it back to 46 s, or 41 s with elbows.
- If the body was already rotating, arms cannot cancel that. They can only keep compensating. At 0.5°/s the robot **holds its target within 3.5°**.
- My earlier "holding error" was flattering, because I had only measured it between arm motions. Measured all the way through, 1.02° became **7.68°** (F258).

![Yaw by 90 degrees with four planners](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/figures/field/gifs/field41_yaw90.gif)
*Turning 90° in yaw at 2× speed. The green box is the target. Top left: one arm at a time. Top right: both arms together. Bottom left: both arms, limiting the swing inside each loop. Bottom right: both arms, limiting the distance from the direct path.*

## Why a loop turns the body

With no external force and no initial spin, the total angular momentum is zero and stays zero. The body's angular velocity is then fixed by the joint velocities:

{% katex %}
H_b(q)\,\omega + H_j(q)\,\dot q = 0 \quad\Rightarrow\quad \omega = -H_b^{-1} H_j\,\dot q
{% endkatex %}

Swing an arm out and back along the same path, and the body turns and then turns back. Move the arm around a **closed loop** instead, for example by tracing a cone, and the arm returns to where it started while the body keeps a small net rotation. This is the same idea as the falling cat. In my model one loop gives up to about 15°.

So the control problem becomes a selection problem:

1. Measure the current orientation.
2. Choose one loop from a table of candidates.
3. Execute it, let things settle for 0.3 s, and go back to 1.

Measuring after every loop makes this forgiving. With an unknown 1 kg in the hand, a single loop's prediction was off by up to 9.9°, and the robot still reached 12 out of 12 targets.

There is also a direct method: solve the equation above backwards for the joint velocities. It needs at least three joints, and the arms soon hit their limits. In my model it gave at most 25°, and in some directions less than 10°, so it is useful for finishing, not for travelling.

## Choosing the loop: three planners

### 1. Greedy: smallest remaining error (stage 40)

This reached every target. With two arms it was not faster than with one, because it moved only one arm at a time.

### 2. Shortest time, two loops ahead, both arms (stage 41)

Three changes:

- Score by **time**: the duration of this loop plus an estimate of the time for the rest.
- **Look two loops ahead**, by comparing all pairs of candidates at once with quaternion dot products.
- Add candidates in which **both arms move together**.

| Two arms, same 24 targets | Reached | Time, median / max | Ratio to stage 40 |
|---|---|---|---|
| Greedy, one arm at a time | 24/24 | 65 / 83 s | 1 |
| Two loops ahead | 24/24 | 54 / 73 s | 0.89 |
| **Two loops ahead + both arms** | 24/24 | **34 / 41 s** | **0.52** |

(The ratio is the median of the per-target ratios.)

What look-ahead mainly buys is not speed but **not getting stuck**. With one arm, scoring by time without look-ahead reached only 21 of 24 targets.

### 3. Stay inside a corridor (stage 42)

The fast planner is not something you would want near a camera or an antenna. Between start and target, the body wandered up to 65° from the direct turn.

I first tried limiting the swing *inside each loop* to 5°. On three 90° examples the whole motion stayed within 12° of the direct turn. Over all 24 targets it drifted up to **53°**. Each loop was small, but the loops added up sideways.

What had to be limited was the distance from the **direct path**, the single rotation from start to target. If (w, v) is the current orientation as a quaternion seen from the start, and n is the axis of the direct turn, that distance is:

{% katex %}
\mathrm{off} = 2\arccos\sqrt{w^2 + (v\cdot n)^2}
{% endkatex %}

![Time against distance from the direct path](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/space_attitude_tradeoff_en.png)
*(a) The price of staying near the direct path. (b) Limiting each loop does not limit the whole turn.*

With a 5° corridor all 24 targets were reached, in a median of 55 s, and the largest measured deviation was 5.1°. At 3° the candidates ran out, and 3 of 24 targets did not arrive.

## Better loops than cones (stage 45)

So far every loop was a cone. I expected simple alternatives, such as diamonds and ellipses in joint space or cones with bent elbows, to help. **None of them beat the cones in any direction** (F259). My estimate that diamonds are best was right only for small loops, and the fast loops are large.

So I stopped guessing shapes and optimised them. Each joint angle became a short Fourier series, and I searched for the coefficients that turn the body fastest in each of 26 directions.

The lesson was in *what* to optimise:

| 5° corridor, same 24 targets | Time, median / max | Ratio to cones |
|---|---|---|
| Cones only | 55.3 / 86.0 s | 1 |
| + loops optimised with no limit | 52.8 / 68.7 s | 0.96 |
| + loops optimised with a 5° swing limit | 49.2 / 58.2 s | 0.88 |
| **+ arm pairs optimised to stay within 4° of the turn axis** | **45.7 / 57.1 s** | **0.83** |
| the same, arms with elbows | 40.6 / 64.5 s | 0.77 |

(Each row adds to the one above, except the last, which is the same set on a robot with elbows.)

Loops optimised without limits were chosen for only 23 % of the moves inside the corridor, against 70 % for the final set. The new shapes only paid off once the optimiser was given **the same constraint the planner would apply**, and once both arms were optimised as a pair. Optimising a single arm under the 5° swing limit gave nothing at all (ratio 1.00).

## Holding still when you are not still (stage 44)

If the body starts with leftover rotation, its angular momentum cannot be removed without an external force. Stop the arms, and the body drifts again. So "holding" means repeating small loops that cancel the drift.

The planner I had chose loops by where the body ends up *after* the loop. When I recorded the motion every 0.05 s, the body turned out to swing 5–8° in the middle of each holding loop. My earlier numbers had been taken only between loops:

| How the error is measured (same controller, 12 runs) | Largest error |
|---|---|
| Between loops only (what I did before) | 1.02° |
| **All the time** | **7.68°** |

The new version predicts the orientation at 25 points inside each candidate loop, drift included. It keeps the loops whose swing stays under a cap of 3.5°, and among those it picks the one that ends closest to the target.

![Holding a target with leftover rotation](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/space_attitude_hold_en.png)
*One of the 12 targets, 60 s after arrival. Each peak is one arm loop.*

Over 12 targets at 0.5°/s, the largest error dropped from 7.68° to **3.46°**. Time spent within 1° went from 69 % to 72 %, using 34 loops instead of 56 (medians). The peak sits almost exactly at the cap, so this is not perfect holding. It is a wobble with a known size.

## What failed

From stage 42 on, I wrote the pass lines down before the main runs. Every miss is logged. All 16 from these stages are in the repository; these are the ones I learned the most from.

| No. | What happened | Cause | What I do now |
|---|---|---|---|
| F249 | The simulation "exploded" but every number stayed finite | servo too stiff for the time step; the arm's inertia is tiny near vertical | stop if angular momentum changes. **Checking for NaN is not enough** |
| F252 | The planner preferred to hardly move at all | the estimate of the remaining time was too optimistic, so every real move looked like a loss | estimate with a speed that is achievable in that direction |
| F253 | The same freeze again, inside the corridor | the second loop ignored the corridor: "do nothing now, turn a lot next time" | apply the limit to every step of the look-ahead |
| F257 | Holding error crept up by 0.2° per loop | minimising only the peak error never pays for going back to the target | cap the peak, minimise the end error |
| F258 | Reported holding error far too small | measured only when the arms were at rest | measure through the whole motion |
| F259 | Hand-picked loop shapes never won | a small-loop argument applied to large loops | optimise the shape |
| F263 | Predictions got worse with the new loops (0.32° → 0.38°) | joints lag slightly behind their commands, more so in loops that turn further | adding the lag to the prediction made the error almost zero |
| F264 | …and the arrival time did not improve | the lag hurts short loops, and those are rarely chosen anyway | leave the correction out |

F252 and F253 are the same mistake twice: **an optimistic look-ahead always thinks waiting is a good idea.** If your planner refuses to move, look at its estimate of the future first.

## How far to trust this

- **Checked against a second model**: the rotation from one cone agrees within 0.0004° with separately written equations from an earlier stage.
- **Numerical**: use RK4 here. With the first-order `implicitfast` integrator the angular momentum changed by 0.02 N·m·s, and the "stopped" body drifted by up to 1.5° in 10 s.
- **Robustness tried** (two arms, both-arms planner, 12 targets each): 1 kg in each hand, body mass −20 %, and 0.2° of orientation noise. All 36 runs arrived.
- **How much a few percent means**: just changing which random arm pairs go into the candidate table moved single targets by up to a factor of 1.39. Differences of a few percent in the tables are noise.
- **Not included**: joint friction, flexibility, and fuel or power use. Nothing here is proven to be time-optimal.
- **Nothing has been compared with a real robot.**

In these stages the simulated clock was also **paused while the planner was thinking**, sometimes for seconds. A real robot does not get that. The next article removes the pause: the same controller as a ROS 2 node, running in real time.

## How AI was used

I use AI heavily and on purpose in this project: writing and running the simulations, checking results, and drafting this article. There are far more runs than I could do by hand. I choose the goals, make the decisions, look at the results, and take responsibility for what is published.

## References

- T. R. Kane and M. P. Scher, "A dynamical explanation of the falling cat phenomenon," *Int. J. Solids and Structures*, 5(7), 663–670, 1969.
- T. R. Kane and M. P. Scher, "Human self-rotation by means of limb movements," *J. Biomechanics*, 3(1), 39–49, 1970.
- Y. Nakamura and R. Mukherjee, "Nonholonomic path planning of space robots via a bidirectional approach," *IEEE Trans. Robotics and Automation*, 7(4), 500–514, 1991.
- R. M. Murray and S. S. Sastry, "Nonholonomic motion planning: steering using sinusoids," *IEEE Trans. Automatic Control*, 38(5), 700–716, 1993.
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.
- Code and full records (Japanese): https://github.com/okamasaya/simulation_AMBAC (`src/ambac/field/attitude*.py`, `docs/41_space_attitude.md` to `docs/46_arm_shapes.md`)
