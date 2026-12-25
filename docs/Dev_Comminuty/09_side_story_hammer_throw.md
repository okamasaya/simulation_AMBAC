---
title: "How Could a Robot Throw the Hammer Past 85 m? It Has the Strength; What It Lacks Is Balance"
tags: [robotics, simulation, python, physics]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F273, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> A side story in the AMBAC series ([entry article](DEVTO_URL_01)). Last time I pushed joints past their limits and found that **most of the margin is delay, and past the limit the ligament shape wins** ([previous article](DEVTO_URL_08)). This time, with the same tools and in the spirit of those "absurd physics" explainer videos, but with serious numbers, I compute **a robot hammer throw**. Every failure is listed. All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Introduction: is Murofushi-level power already easy for a robot?

The robot used so far (97 kg, leg servo limit 250 N·m) is about as strong as a trained adult, and it kept hitting **balance and delay** before strength. So what would the same-sized body need to throw the men's hammer (7.26 kg, 1.215 m long) beyond **85 m**, past Koji Murofushi's personal best of 84.86 m?

A human thrower spins with the whole body for four turns and spends time on one foot. A robot whose waist can spin without limit can **keep both feet on the ground and spin as many times as it likes**. Something only a robot can do. That is the "absurd" core of this story.

Three questions:

1. **Distance**: the release speed needed for 85 m (air drag, release height, angle, wind)
2. **What spinning takes** (formulas): pull, power, floor friction, counter-rotation of the CoM, delay
3. **A "turntable robot" in MuJoCo**: with an endlessly rotating waist yaw, can it reach release speed? Which comes first: feet slipping, tipping, lifting, or twisting?

## What I did

### A. Speed needed for 85 m

The hammer is a point mass with air drag ({% katex inline %}\frac12 \rho C_d A |v| v{% endkatex %}). The head is a 12 cm sphere; at 29 m/s the Reynolds number is about {% katex inline %}2.3\times10^5{% endkatex %} (just below the drag crisis), so {% katex inline %}C_d \approx 0.47{% endkatex %}; adding the wire and grip gives {% katex inline %}C_dA = 0.0065\ \mathrm{m^2}{% endkatex %}. Release height 1.6 m, distance measured from the inside edge of the circle.

| Quantity | Value |
|---|---|
| Release speed for 85 m (human: releases moving forward) | **29.20 m/s** (angle 44.2°, flight 4.2 s) |
| Turntable robot (releases in place) | **29.31 m/s** |
| Without air drag | 28.68 m/s (drag costs 0.52 m/s) |
| Distance gained per 1 m/s | 5.5 m |
| Systematics (drag, height, position, wind, air density, one at a time) | ±0.28 m/s combined |

I predicted the best angle would be 40–43°; it was **44.2°** (F154). At a fixed speed, the optimum stays near 44° even with drag. Athletes' 35–42° is not "the best angle" but "lower angles make it easier to produce speed", a constraint of the body. The two are different optima.

### B. What spinning takes

| Quantity | Robot (29.31 m/s) |
|---|---|
| Radius from the axis, spin rate | 1.77 m, 2.6 rev/s |
| Pull | **3,510 N (358 kgf, 3.4× body + hammer weight)** |
| Friction coefficient needed to hold it with friction alone / body mass needed (μ 0.6) | **3.4 / 590 kg** |
| Counter-rotation of the CoM (whole-body radius) | 12.4 cm |
| Radius and pull with counter-rotation | 1.60 m, **3,890 N** |
| CoM position error from a 50 ms delay | 47° of phase, 13.9 cm (half the foot length is 13 cm) |
| CoP circling from the wire's sag | 8.0 cm |

Half the answer is already here. The pull is 3.4× body weight, **far beyond what shoe-on-concrete friction (0.5–0.8) can hold**. Unless the robot weighs 590 kg, it has to **swing its body the opposite way from the hammer (counter-rotation) and hold the pull with its own inertia**, the move human throwers call "countering".

And a 50 ms delay at 2.6 rev/s is 47° of phase, 14 cm of position error. **If the robot measures first and then decides where to put its body, the delay alone is larger than its foot.**

### C. The turntable robot (MuJoCo)

| Part | Content |
|---|---|
| Legs | 30 kg, two feet (26 × 10 cm, 0.45 m apart). Fixed to the world; the floor force needed to keep them fixed is measured every step |
| Hip point | 1.30 m above the legs. The upper part (trunk + arms, 67 kg) can move in x, y, z (legs and hips lumped) |
| Tilt of the spin plane | 20° → 40° (release angle ≈ tilt) |
| Waist yaw | Unlimited rotation, limit 250 N·m |
| Arms and hammer | 0.62 m from the axis to the grip; the grip is a ball joint + wire + head |

From a state already spinning at 14 m/s after the preliminary swings, the robot speeds up with a planned torque and releases when the measured (delayed) hammer speed reaches the target. 16 individuals (friction 0.5–0.8, trunk mass ±10 %, CoM offset ±2 cm, hammer length, arm length, yaw inertia).

Five ways to make the counter-rotation:

| Scheme | Content |
|---|---|
| lock | No counter-rotation; the hip is fixed above the legs |
| stiff_ff | Stiff servo to a counter-rotation position computed from the plan |
| stiff_fb | Position from the delayed measured hammer direction, stiff servo |
| stiff_pred | Same, but rotated ahead by the delay (prediction) |
| **soft** | Make the hip **compliant** sideways and **don't decide** the counter-rotation; the upper body and hammer orbit their common CoM on their own |

### What I stepped on while building it

Before the main run, while building the model with one nominal individual:

- **F149**: At first the legs just stood on the floor, and every scheme fell over immediately. The hip point is 1.3 m high, so 100 N sideways pushes the CoP outside the foot. That made it impossible to separate what the limit was. I fixed the legs to the world and measured "the floor force needed to stay fixed" (the same idea as a ZMP analysis).
- **F150**: The internal force of a world-fixed body did not appear in MuJoCo's `cfrc_int` (fixed bodies are not in the accumulation). I computed it from the child forces and its own weight and checked it against momentum differences.
- **F151**: The first soft scheme **estimated the common CoM from a mass model and fed it back**. With ±10 % mass variation, the estimate picked up a rotating component that became a 300–900 N rotating force, and the robot fell. Near something spinning fast, model error comes out as a rotating force. I switched to a low-pass form that uses no model.
- **F152**: Putting a 50 ms delay into the tilt and yaw servos made them oscillate (50 ms is 144° of phase for an 8 Hz loop). I went back to the split used since stage 31: local joint servos are fast; only the external measurement is delayed.
- **F153**: The planned speed only reached 26–28 m/s. I had forgotten that counter-rotation shrinks the hammer's radius (1.77 → 1.60 m). The lighter the thrower, the more radius it loses.
- **F155**: The release trigger fired at a downward point: released at −24°, 3.9 m.
- **F156**: Starting from 10 m/s after the preliminary swings, the hammer scraped the floor. At low speed the pull loses to gravity and the hammer sags. **The slow preliminary swings are the hardest part for a turntable robot.** I started from 14 m/s and left this as an open problem.
- **F157**: Supporting the upper body at its nominal mass made it sink by the 7 kg of individual variation. I assumed the robot can weigh itself before throwing (a robot can).

Only after these fixes did I write and commit the predictions (pre-registration) and run the main computation.

## Results: decide stiffly and it falls; let it follow softly and it stands

![The mock spinning the hammer](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art09_hammer.gif)
*The mock in motion (1/2 speed, one of the 16 bodies). Left to right: stiff counter-rotation (50 ms delay), soft with no delay, soft with 50 ms delay. The legs are fixed and the floor force needed to keep standing is measured; the picture freezes where it passes the limit.*

| Scheme | Delay 0 | 20 ms | 50 ms | 100 ms | How it fails |
|---|---|---|---|---|---|
| lock | 0/16 | 0/16 | 0/16 | 0/16 | As soon as judging starts (friction needed is orders of magnitude off) |
| stiff_ff | 0/16 | 0/16 | 0/16 | 0/16 | Same |
| stiff_fb | 0/16 | 0/16 | 0/16 | 0/16 | Falls (even at zero delay, CoP 3.5× outside the foot) |
| stiff_pred | 0/16 | 0/16 | 0/16 | 0/16 | Falls |
| **soft** | **4/16** | **13/16** | **16/16** | **16/16** | Only falls (in the first 0.4 s of speeding up) |

- **Computing the counter-rotation position and holding it stiffly made everyone fall, even with zero delay.** The real, natural counter-rotation differs from the formula by mm to cm (arms, carriage, wire sag). A stiff servo turns that difference into hundreds of newtons into the legs. With the hip 1.3 m up, 100 N is 130 N·m, enough to push the CoP outside the foot.
- **The soft scheme reached 16/16 at a 50 ms delay**: release speed 30.5 m/s, angle 40.6°, estimated distance **90.7 m [90.0, 92.0]**, 3.9 s and about 9 turns from start to release.
- Inside the soft runs: max lateral force 45 N, friction ratio needed 0.064, max yaw torque 140 N·m. **Leg force and yaw torque have plenty to spare; only the CoP is at the edge** (0.88 of half the foot length).

The same answer as last time, "what works against delay is passive structure": **decide and it falls; let it follow and it stands.**

### But more delay meant more success (a wrong prediction)

I predicted 8–14/16 for soft, with delay making little difference. It was 4 / 13 / 16 / 16: **the longer the delay, the more successes** (F158).

Digging into the time series, a little rotating motion of the upper body survived the low-pass filter and produced a 30–40 N sideways force at the spin period. Delay shifts the phase of that force. At 50 and 100 ms it happened to shift to the side that cancels the CoP circling from the wire sag. **Delay did not help; with no margin, the phase of the residual force decided hit or miss.**

As a check, a 4th-order filter halved the residual force, and then the results were 11 / 10 / 7 / 0: **worse with delay**. In every variant the margin was 10–20 %, and fine details of the control decided the outcome.

**Adding margin in hardware removed the dependence on fine details.** A 30 cm foot, 30 kg of ballast in the legs and a faster spin together gave 16/16 even at 100 ms delay, distance 93.9 m.

### Fixes and variations

| Soft, 50 ms delay | Success | CoP ratio (median) |
|---|---|---|
| Nominal | 16/16 | 0.88 |
| Foot 26 → 30 cm | 16/16 | 0.77 |
| +30 kg in the legs | 16/16 | 0.69 |
| Grip 3 cm higher | **4/16** | 1.04 |
| Planned torque 110 N·m | 9/16 | 0.99 |
| 12 m/s after preliminary swings | 10/16 | 0.99 |
| Compliant spring at 0.3 Hz | 0/16 | 10.5 |
| Grip damping 60 | numerically diverged | – |

- I predicted **raising the grip by 3 cm would cancel the wire sag**; it made things worse (F159). Spinning in a flat plane, the sag explains the CoP circling well (7.2 cm vs 8.0 cm from the formula), and raising the grip cuts it to 6.7 cm. In the real run it got worse because, while speeding up on a tilted plane, the grip offset created a different moment. The cancelling dimension changes with speed and tilt, so a fixed dimension is not enough.
- Grip damping 60 diverged numerically (F160): the wire's twisting inertia about its own axis is tiny, so the damping/inertia time constant became shorter than the timestep.
- I predicted a 60 N·m planned torque would improve things by 5 % or more; it was −4.5 % (F161, a small miss).
- Comparing stiff schemes (fb vs pred) by "the speed at which the limit is first exceeded" showed no difference, because both fail right away (F162). I should have compared the size of the CoP ratio.

### Faster does not break balance

Soft, 50 ms delay, increasing the release speed:

| Release speed [m/s] | 29.9 | 32 | 34 | 36 |
|---|---|---|---|---|
| Estimated distance [m] | 88 | 101 | 113 | **126** |
| Success | 16/16 | 16/16 | 16/16 | 16/16 |
| Pull on the grip [kN] | 4.0 | 4.6 | 5.2 | **5.8** |

**At 36 m/s, an estimated 126 m (1.45× the 86.74 m world record), all 16 stay up**, and the CoP ratio even drops a little (0.88 → 0.84). A turntable robot can spin as long as it likes, so balance does not depend on speed. The limit becomes **whether the grip (hand, wrist, arm) and the wire can hold 5.8 kN (about 600 kgf)**.

![Robot hammer throw](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai12_hammer_en.png)
*Side story 12: (a) speed needed for 85 m, (b) a successful run, (c) CoP under the feet, (d) success per counter-rotation scheme vs delay (stiff schemes fall, soft stands), (e) faster release keeps balance, (f) fixes and systematic variations*

## Everything that went wrong

| No. | What | Why | Lesson |
|---|---|---|---|
| F149 | Legs just standing: every scheme fell at once | Could not separate which limit was hit | Measure the floor force needed instead |
| F150 | No internal force for a world-fixed body | Fixed bodies are not accumulated | Compute from child forces and own weight; check with momentum |
| F151 | Feeding back a mass-model CoM estimate made it fall | Model error becomes a 300–900 N rotating force | Near fast-spinning things, model-free forms are robust |
| F152 | Delay in the tilt/yaw servos made them oscillate | 50 ms is a large phase for a fast loop | Local servos fast; only external measurement is delayed |
| F153 | Planned speed not reached | Counter-rotation shrinks the radius | Lighter throwers lose more radius |
| F154 | Best-angle prediction missed (44.2°) | Athletes' angles are a body constraint | Best angle and best achievable speed are different optima |
| F155 | Release fired pointing down | How the trigger started | Release at the maximum near the target angle |
| F156 | Hammer scraped the floor in slow preliminary swings | Slow means sag | Preliminary swings are the hardest part (open) |
| F157 | Sank when supported at nominal mass | 7 kg difference | Weigh yourself before throwing |
| F158 | More delay, more success | Hit-or-miss phase of the residual force | With 10–20 % margin, fix it in hardware |
| F159 | Grip +3 cm made it worse | A different moment on the tilted plane | The cancelling dimension varies with speed and tilt |
| F160 | Grip damping 60 diverged | Twist time constant shorter than the step | Add twisting inertia or lock it |
| F161 | Torque 60 improved less than predicted | The tilted part does not act on the spinning part | Small miss |
| F162 | No visible difference between stiff schemes | Both fail immediately | Compare the size of the ratio, not how fast it fails |

This round had more failures **while building** than in the main run. F151 (with a model, model error becomes force) and F158 (with no margin, small details decide) are lessons that apply directly when building robot controllers.

## About the errors

- **Statistical**: success rates with Wilson 95 % intervals over 16 individuals (0/16 is [0, 0.19], 16/16 is [0.81, 1.00]). Soft at 50 ms: 90.7 [90.0, 92.0] m.
- **Computational**: re-running soft at 50 ms with a 0.25 ms timestep keeps 16/16, no individual changes verdict, distance differs by 0.01 m. Flight distance changes by under 1 mm with the step.
- **Systematic**: what swung success between 0/16 and 16/16 was the soft spring, filter cutoff, grip damping, torque and preliminary swing speed, **all fine details of control**. Foot size and ballast only ever added margin.

## Where things stand: what a robot needs to throw past 85 m

1. **Speed needed**: 29.3 m/s (spinning in place)
2. **Power is enough**: a hand that holds 3.5–4 kN of pull, about 1.5 kW and 140 N·m at the yaw. The servos used so far are enough. **Murofushi-level "strength" is no longer hard for a robot.**
3. **What is missing is balance**: the pull is 3.4–3.8× body weight, beyond floor friction. The only way is to swing the body the other way (counter-rotation).
4. **Decide the counter-rotation and it falls; let it follow and it stands.** What works against delay is passive structure.
5. **But the margin is only 10–20 %.** Bigger feet and heavier legs reduce reliance on fine control.
6. **The absurd answer**: a turntable robot stays up even at 36 m/s (126 m). The limit is a grip and wire that hold 600 kgf.

So: **"to throw past 85 m, you need big feet, a soft waist and a hand that can hold 600 kgf, more than strength."** I have not checked whether the rules would allow an endlessly rotating waist or a turntable throw. Just in case.

## Next

- Rising from slow preliminary swings (F156): swing overhead like a human, change the tilt
- Comparison with the human way (whole-body turns with time on one foot): what limits you while on one foot?
- The structure of the grip and wire (a hand that takes 5–6 kN; load at release, using last time's "let the shock slip" idea)
- Cancelling the CoP circling (grip height adapted to speed and tilt)

Next, with the same "beyond the limit" tools, the performance boosts of fiction: Trans-Am and V-MAX.

## References and sources

- World Athletics: men's hammer world record 86.74 m (1986) and hammer specifications (7.26 kg, length 117.5–121.5 cm).
- Koji Murofushi's personal best, 84.86 m (2003).
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`sims/bangai12_hammer.py`, `docs/32_hammer_throw.md`)
