---
title: "Does Gundam's AMBAC Really Work? Testing It with a CPU-Only Home-Made Simulator — No Robot, No GPU"
tags: [python, robotics, physics, simulation]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F277, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> This is the entry point (overview) of a series. The results are in the [next article](DEVTO_URL_02), and the math, error analysis and failure log are in the [book (Japanese)](https://github.com/okamasaya/simulation_AMBAC/tree/main/books/ambac-cpu-simulation). All code and numbers are public on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Abstract

Developing **physical AI** (AI that has a body and acts in the real world) runs into well-known walls: expensive hardware, the sim-to-real gap, learning that does not know physics and gets stuck, and calibrating the real machine.
In this series I ask how far **cheap simulation that runs on an ordinary PC's CPU** can go against these walls, **without a real robot and without the GPUs that high-fidelity simulators assume**. As the test bed I use **AMBAC** (Active Mass Balance Auto Control) from *Mobile Suit Gundam*: changing the body's attitude by the reaction of swinging the limbs.

Three findings:

1. **AMBAC is physically sound.** Even in space, where angular momentum is conserved, moving the limbs "in a loop" lets the body turn to any angle (a geometric phase). Because of the square–cube law, however, an 18 m machine needs about two minutes to turn 90°.
2. **Learning can discover AMBAC, but it needs structure.** A policy given only a reward fell into a local optimum that swings the limbs to the joint limit and stops. Given the structure of "an oscillator that draws a loop", it reached 98 % of the theoretical upper bound and beat a hand-designed controller.
3. **A "virtual robot with hidden answers" lets you design the calibration procedure before you have hardware.** From the body's wobble alone, the hidden limb masses and inertia were recovered with about 1.2 % scatter per trial. And the "≈2 % error" seen along the way turned out to come **not from the estimator but from the virtual robot's own first-order integrator**. Switching it to RK4 brought the noise-free error below 0.08 %.

Cheap simulation is no substitute for a real machine. But it is **a tool for deciding what to bring to the real machine** (which structure to give the learner, how to split work between learning and control, which calibration values to measure). That is the claim of this series.
Since then the series has spread to the lower body (walking, squatting, landing) and to "superhuman" moves from figure skating and fiction. The common answer that emerged is that **in a world with inertia, stopping is the key**. What set the limits was not the force to move fast, but a way to stop without delay (passive structures like ligaments) and the choice of which body part absorbs the load.
The next goal is to turn these calculations into **a package that plugs into a physics engine**. It will be built first as a MuJoCo plugin, carrying a **real-time calibrator** combined with my own AutoML package, UC-AutoMaiL. A first ROS 2 node already runs; Unity is a goal beyond that.

![Turning by looping an arm and a leg in space](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/01_space_loop.gif)
*Space test field: looping an arm and a leg turns the body little by little, though nothing pushes it from outside (rendered with MuJoCo)*

---

## Introduction

### What is AMBAC?

AMBAC is a concept said to have been introduced as science-fiction background ("SF kōshō", the fan culture of rigorously examining a story's technology) in the 1981 book *Gundam Century*, which supported the world of *Mobile Suit Gundam* (1979).
It was one of the reasons given for why the mobile suits are humanoid: "in space, you can change your orientation by the reaction of swinging your arms and legs, without using propellant".

This is not made up. An object free of external forces conserves angular momentum, so swinging an arm to the right turns the body to the left.
Kane and Scher studied how astronauts can reorient themselves with limb motions in 1970, and the same pair explained how a falling cat twists in mid-air to land on its feet.
In 2025, the Japanese astronaut Takuya Onishi mentioned AMBAC when he controlled his attitude with his legs aboard the International Space Station, and Gundam fans loved it.

But some naive questions come up right away.

- Swinging an arm turns the body the other way. But **when you bring the arm back, doesn't the body come back too?**
- Even if a human can turn, can an **18-meter giant robot** do the same?
- Wouldn't you **fall over** if you tried this on the ground?
- Is the famous line "the legs are just decoration" actually true?

### The starting question

Starting from AMBAC and robot anime and games, this repository asked one more question:

> **Is walking on two legs really well balanced? Why do humans have two legs?**

In anime, humanoid machines stand and fight on two legs as a matter of course. But putting a high center of mass on top of the narrow support of two soles is obviously unstable in a static sense.
Yet humans stand on two legs, carry loads and climb steps. I decided to check the reasons seriously, in the language of rigid-body mechanics, geometric mechanics, control theory and machine learning.

Spoiler: **statically, bipedal balance is poor.** Just holding a 10 kg load at the end of the arm makes the biped fall over, even while standing still.
It can still stand because of **active balance using a heavy, movable upper body** (bending the waist back or forward, the "hip strategy", which is a ground version of AMBAC), and because of **how well legs handle steps at human size**.
When you change the conditions (space, flat ground, steps; human size, giant size), which shape wins keeps changing. The conclusion of stage 1 was that **you need to choose the shape for the purpose**, like "assembling" a machine from parts in the *Armored Core* games.

### Why use AMBAC as a test bed?

The other motivation is more practical.

Developing physical AI, that is, AI with a body that acts in the real world like a robot, faces well-known walls.

| Wall | What it means |
|---|---|
| Expensive hardware | Every trial risks breaking things and costs time |
| Sim-to-real gap | A policy learned in simulation does not work on the real machine |
| Exploration and structure | Learning with only a reward does not know the physical structure and falls into local optima |
| Calibration (system identification) | Which test, and with what accuracy, measures the values that bridge simulation and reality: mass, inertia, friction, motor characteristics |

Large-scale GPU simulation is a strong way to brute-force the sim-to-real gap. But it is out of reach for individuals without computing resources.
I **don't own a single real robot, nor a latest-generation GPU.** Every calculation was done on an ordinary PC (and cloud CPUs).

So I turned the question around:

> **What can cheap, CPU-only simulation answer about the problems of physical AI, and what can it not?**

AMBAC is a very convenient test bed for this question.

- **There is a single basic equation.** For a machine free of external forces, the body's orientation θ and the joint angles q are related by θ̇ = −Γ(q)·q̇, and that's it.
- **The answers can be computed separately.** The optimal loop shape and the theoretical upper bound within the joint limits can be found independently of learning, so learning and calibration results can be "checked against the answer key".
- **It contains a difficulty that is essential for learning.** The net rotation comes only from the "order and combination" of motions (a nonholonomic system), so naive learning does not work.

In other words, AMBAC is both **a romance for Gundam fans** and **a small, honest test bed on which physical-AI methods can be checked against known answers**.
In this series, the technology is the backbone, and AMBAC and Gundam appear when I talk about *why* I want to check things.

### My position, and the attitude of this series

This is a personal investigation, not my day job's research. That's exactly why I care about two things.

- **Evaluate the errors.** Numbers come with statistical error (scatter between trials), computational error (numerical accuracy) and systematic error (bias from assumptions or instrument quirks), separately. That is how particle-physics experiments do it. A latecomer can only stand out by being scientifically right and doing what others haven't.
- **Record the failures.** I keep not only what worked but also what didn't, and why. If I fail in the same way as earlier research did, that is evidence that my hypotheses and logic follow the same path, and it gives me a foothold to catch up.

---

## What I did (summary)

Details are in the [next article](DEVTO_URL_02) and the book. Here is only the overall flow.

### Stage 1: shapes and what they mean (Python, Sim01–10)

I wrote simple models made of rigid links in Python and studied what the shape of a machine means for attitude control, stability and mobility, in space and on the ground.

- **The physics of AMBAC**: Swinging one arm back and forth turns the body by −16.04°, then it returns (reversible). Looping two joints, an arm and a leg, turns the body by +2.98° per cycle, matching the area integral of the "curvature" enclosed by the loop (Stokes' theorem). A reaction wheel is a special case of AMBAC; that AMBAC cannot stop a rotation and that a wheel saturates its momentum are the same phenomenon.
- **The wall for giant robots**: The torque needed grows with the 5th power of size, while the torque a geometrically scaled motor can deliver grows with the 3rd power, so AMBAC's speed falls inversely with size.
- **Learning**: Only the policy given the structure of "an oscillator that draws a loop" succeeded.
- **On the ground**: Swinging the arm fast tips the cart over by reaction, and the safe minimum time scales with √(size / gravity) (Froude scaling). A human-sized biped climbs steps more than twice as high as a tank-type machine, but this reverses at 18 m.
- **The 3D shoulder**: "Codman's paradox" of the human shoulder is the same geometric phase as AMBAC. Folding the arms needs a 3-DOF shoulder including twist, plus a shoulder blade.

### Stage 2: testing assembled shapes in a simulation field (MuJoCo, steps 1–17)

I built a "test field" and "stages" inside the PC (like the practice mode of a fighting game) and used the MuJoCo physics engine to assemble machines from a parts list (JSON) and move them.

![Biped (no waist / with waist) and tank-type with waist](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/03_biped_vs_tank.gif)
*Without a waist, the biped cannot carry the load. Even with one, the tank-type with the same waist is about 30 % faster*

- **Validating the simulator itself**: Before moving on, I checked that the stage-1 Python equations and MuJoCo agree: −16.0356° vs −16.0356° for the arm swing, +2.963° vs +2.970° for one loop.
- **What disturbs the body is *stopping* the arm**: On the ground, the friction under the machine absorbs the arm's reaction up to the torque at which the body starts to rotate. What pushed it past that threshold was the sudden braking caused by the lag of the position servo.
- **Ground AMBAC**: Using the asymmetry of friction, just "swing fast, return slowly" with the arm changes the heading of the body.
- **Separate the functions**: Moving with a motor and stopping/holding with an MR-fluid brake improved speed, precision, energy use and holding without power, all at once. That this seems to follow the same order as the in-universe "magnet coating" and "movable frame" is, personally, the part that excited me most (I keep it as a suggestion only).

![Countermeasures against the arm's reaction](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/08_arm_reaction_countermeasures.gif)
*Stiff shoulder / compliance / counter-rotating weight: the body turns when the stopping reaction exceeds the friction threshold*

### Calibration: a virtual robot with hidden answers, and error analysis

Since I have no real robot, I built a **"virtual robot" whose masses and inertia are secretly shifted**, and hid the true values from the estimator. Gyro and encoder readings are simulated with noise, and the task is to recover the hidden values from the body's wobble.

At first the result was "≈2 % error". But I noticed that all 5 trials were on the plus side, and when I re-evaluated statistical, computational and systematic errors separately:

- a bias of +1.2 to +1.8 % remained even with all noise removed,
- the bias was proportional to MuJoCo's time step,
- and the cause was that **the first-order integrator (`implicitfast`) of the virtual robot built from the parts list slightly broke L = 0**.

With RK4, the noise-free error dropped below 0.08 %, and over 50 trials the bias was no longer significant (scatter per trial 1.2–1.4 %).
It also turned out that the absolute values follow the total-mass assumption one-to-one (a ±2 % assumption gives a ±2 % systematic error).

I then brought the **kinematic fit** from particle physics (refitting the measurements themselves under physical constraints) to calibration. The per-estimate error σ was estimated correctly (pull with mean 0 and standard deviation 1), and sequential updates adding one loop at a time shrank σ from 1.8 % to 1.0 %.
However, the integrator's systematic error did not show up in χ². **A good fit does not guarantee the absence of systematic error** — that was a lesson too.

---

## Where things stand (December 2026)

- **Stage 1 (shapes and meaning) is complete**, written up as technical reports of 87 and 159 pages (Japanese).
- **Stage 2 (simulation field) has reached step 52.** Steps 1–17 cover space and the upper body; from step 18 on it is the lower body (walking, recovering from pushes, MPC with servo lag, a figure-style articulated ankle and toes, squats, a double-jointed knee, ligament-like stoppers, and what happens beyond the joint limits). Step 37 looks at how to share out the braking when an arm holding a weapon has to stop: which joints stop it and which ones absorb the rest.
- **Steps 38–39** moved to a tracked robot with an upper body: how it stops naturally, and what the waist does while braking ([#13](DEVTO_URL_13)).
- **Steps 40–52 went back to space and to AMBAC itself.** Given a target orientation, a floating robot now finds the arm motions that reach it (24 of 24 random targets, within 0.5°) and holds it even with leftover rotation ([#16](DEVTO_URL_16)). Step 49 also estimates a constant gyro bias, and steps 50–52 make it work when planning is 12 times slower (simulated; 12 of 12 targets reached and held). The same controller runs in real time as a ROS 2 node, and the motion can be exported as Maya keyframes ([#17](DEVTO_URL_17)). The import has not been tried in a real copy of Maya yet.
- **Side stories 01–16**: arms in a triple axel, inertia in fiction (a lifting turn from *Future GPX Cyber Formula*, a monorail landing from *D-LIVE!!*), Kamen Rider Agito's two weapons, a robot hammer throw past 85 m, Gundam 00's Trans-Am, Layzner's V-MAX, the superhero landing, and pose checks for Kamen Rider stances. The pose-check app can also copy a pose from a photo or a video ([#15](DEVTO_URL_15)).
- The write-ups (Japanese) now cover everything up to ROS 2 and Maya: a full paper (64 pages) and two technical reports for stage 2 (68 and 52 pages). Shorter letter papers (about 4 to 6 pages each) cover four themes: the main study, the triple axel, how to stop, and attitude control in space. The log of what did not work has grown to F1–F277.
- My own AutoML package **UC-AutoMaiL** (0.4.1a3 on PyPI) is used for estimation (EKF/UKF) and search (simulated annealing). I re-ran every result that uses it on the latest version: no conclusion changed, only how one speed figure in step 30 is read.
- **Packaging has started.** An engine-independent core (joint limits, sharing out the braking, look-ahead) now exists as a Python reference implementation, with an agreed interface to physics engines and MuJoCo plugged in. A draft spec (units, rejected inputs) and golden vectors check that other languages give the same answers: a C++ core matches them within tolerance on Windows, macOS and Linux. A Python plug-in for the animation tool Maya is in beta and waiting for its first run in real Maya.
- **Nothing has been compared with reality yet.** Many numbers rely on assumed part values.

## What's next

- **More packaging**: move the braking allocation and look-ahead into the C++ core and ship it as a **MuJoCo plugin**, usable together with UC-AutoMaiL.
- **A real-time calibrator**: a component that keeps correcting the body's parameters from sensor readings. It moves the sequential, kinematic-fit-style calibration I have been testing to real time, and when measured values drift or the load gets high, it decides which body part absorbs it. UC-AutoMaiL 0.4.1a3's EKF takes about 54 μs per step, fast enough for 1 kHz control.
- **ROS 2 and Unity**: ROS 2 was on hold because I thought my PC was not powerful enough. It turned out to run natively on Windows, and the attitude controller from step 40 on is the first node ([#17](DEVTO_URL_17)). Unity is still a future goal.
- **Side story: test the home-made simulator with a real rigid body and IMUs.** Attach two iPhone SE (3rd gen.) to a 1 m aluminum angle (20 × 20 × 2.0 mm, about 204 g) and record with phyphox. This is the first step toward checking whether the simulator matches reality.

---

## How to read this series

| If you want | Go to |
|---|---|
| What I did and what I found (results and figures) | [#2 What I did, where things stand, and what's next](DEVTO_URL_02) |
| Everything, including math, error analysis and failures | [Book (Japanese, 14 chapters)](https://github.com/okamasaya/simulation_AMBAC/tree/main/books/ambac-cpu-simulation) |
| Testing with a real rigid body and iPhones | [#3 side story: testing with a real rigid body and iPhones](DEVTO_URL_03) (draft; measurement still to come) |
| A fan's SF commentary | [#4 Testing a 1981 sci-fi concept on a 2026 PC](DEVTO_URL_04) |
| Side story: arms in a triple axel | [#5 Triple axel with arms overhead](DEVTO_URL_05) |
| The lower body and "how to stop" | [#6 Robots are defined by how they stop](DEVTO_URL_06) |
| Side story: lifting turn and monorail landing | [#7 Stop, catch, don't rotate](DEVTO_URL_07) |
| How far can a joint go past its limit | [#8 Beyond the limits](DEVTO_URL_08) |
| Side stories: hammer throw, Trans-Am and V-MAX, superhero landing | [#9](DEVTO_URL_09), [#10](DEVTO_URL_10), [#11](DEVTO_URL_11), [#14](DEVTO_URL_14) |
| Sharing out the braking, tracked robots | [#12](DEVTO_URL_12), [#13](DEVTO_URL_13) |
| Copying a pose from a photo or video | [#15](DEVTO_URL_15) |
| Pointing a floating robot with its arms only | [#16](DEVTO_URL_16) |
| ROS 2 in real time, and on to Maya | [#17](DEVTO_URL_17) |
| Code, numbers, technical reports | [GitHub: okamasaya/simulation_AMBAC](https://github.com/okamasaya/simulation_AMBAC) |

Science-fiction settings that fans have seriously examined are a treasure trove of testable hypotheses. Everything is public, so if you find a mistake, please tell me.

## How AI was used

I use AI heavily and on purpose in this project: writing and running the simulations, checking results, and drafting the articles. There are far more runs than I could do by hand. I choose the goals, make the decisions, look at the results, and take responsibility for what is published.

## References

- *Mobile Suit Gundam* (TV anime, 1979, Nippon Sunrise)
- *Gundam Century* (Minori Shobō, 1981); said to be where the AMBAC concept was first presented as SF background
- T. R. Kane and M. P. Scher, "Human self-rotation by means of limb movements," *J. Biomechanics*, 3(1), 39–49, 1970.
- T. R. Kane and M. P. Scher, "A dynamical explanation of the falling cat phenomenon," *Int. J. Solids and Structures*, 5(7), 663–670, 1969.
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.
- Article introducing Takuya Onishi's mention of AMBAC (Japanese): https://www.oricon.co.jp/news/2385521/full/
