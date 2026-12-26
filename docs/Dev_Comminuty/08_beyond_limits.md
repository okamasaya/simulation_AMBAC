---
title: "Pushing Robot Joints Past Their Limits in Simulation: Most of the Margin Is Delay, and Past the Limit the Ligament Shape Wins"
tags: [robotics, simulation, python, physics]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F277, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> The AMBAC series continues. Starting from Gundam's AMBAC (changing your attitude through the reaction of swinging your arms and legs), I have been asking what CPU-only simulations can tell us about physical AI ([entry article](DEVTO_URL_01)). The conclusion so far was that **in a world with inertia, stopping is the key** ([article 06](DEVTO_URL_06)). This time I went one step further and deliberately **pushed past the limits** to see what happens when a joint cannot stop in time. Every wrong prediction and every build mistake is in here. All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Introduction: how many degrees is "a little margin"?

A movie first. I drop a box with legs from a low height.

![The mock dropped onto the floor](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art08_landing.gif)
*Left to right: two feet from 0.2 m, two feet from 0.5 m, one foot on the toes from 0.2 m. Only the left one keeps its balance; the other two fall over (1/3 speed, a 97 kg robot, one of the 16 bodies).*

These heights are nothing special for a person, but a body that cannot finish stopping falls over. This article is about where that line is.

In walking, squatting, landing and swinging a weapon, the first thing to hit its limit was always the stopping. So the next questions were:

- When a motion **keeps a little margin** in reserve, **how many degrees** does that margin need to be?
- If the margin runs out and the joint **hits the end of its range**, how much load and G does the structure take? What stopper shape survives?
- If the whole body is pushed harder and harder, **where does it hit the limit first, and how does it fail**?

A human joint has ligaments at the end of its range. They get stiffer the more they stretch, and they are viscous. A robot joint ends in a metal stopper or a software limit. Watching what happens past the limit should show **what to leave to control and what to leave to structure**.

It is a simple simulation, so the answers are about direction, not precision.

## What I did

### Two rigs and one formula

Two rigs (MuJoCo, Python, CPU only):

**A. Single-joint rig.** Each joint is a 1-DoF hinge, and everything beyond it is lumped into one inertia {% katex inline %}I{% endkatex %} (the inertia with the other joints locked). Legs come from the robot used so far (97 kg, leg servo limit 250 N·m, toes 60 N·m). Arms come from side story 10's human arm, with and without the Flame Saber prop (0.6 kg).

**B. Whole body.** The biped from earlier stages (articulated ankle and actuated toes, a human knee or a double-jointed knee, with or without a ligament), with 16 individuals (trunk CoM offset, trunk mass ±10 %, friction 0.5–1.0), pushed until it failed in:

- a two-foot landing (dropped from 0.05–1.5 m)
- Kuuga's one-leg toe landing (0.05–0.8 m)
- a fast squat (time to reach the bottom 1.0–0.15 s)

The predictions rest on one formula. If a joint moving at speed {% katex inline %}\omega{% endkatex %} gets a "stop" command, it keeps going for the delay {% katex inline %}t_d{% endkatex %}, then brakes at the maximum torque {% katex inline %}\tau{% endkatex %}, so it travels

{% katex %}
\theta_m = \omega\, t_d + \frac{I\omega^2}{2\tau}
{% endkatex %}

before it stops. The first term is the **delay part**, the second the **braking part**. That is the margin to keep.

### Predictions written before running (pre-registration)

In this series I commit the predictions and judging rules together with the script before running the main computation.

| Prediction | Content |
|---|---|
| H1 | The stopping angle follows the formula (simulation / formula = 1.00–1.15) |
| H2 | High-inertia joints (hip, shoulder or wrist holding the weapon) are set by the **braking part**; the others by the delay |
| H3 | After normalisation, each stopper shape gives the same curve for every joint |
| H4 | Past the design point, a slip clutch (constant force) keeps load low but overruns more; a quadratic spring (ligament shape) keeps overrun low but loads more |
| H5 | Load on hitting a hard end ≈ {% katex inline %}2I\omega/t_c{% endkatex %} ({% katex inline %}t_c{% endkatex %}: the end's stiffness time constant) |
| H6 | Height at which half survive a two-foot landing, {% katex inline %}h_{50}{% endkatex %} = 0.9–1.3 m |
| H7 | One-leg landing: {% katex inline %}h_{50}{% endkatex %} ≤ 0.2 m, failing by falling over (balance limit) |
| H8 | Fast squat starts failing at 0.3–0.4 s; below 0.25 s it cannot brake at the bottom |
| H9 | Softening the servos lowers landing G by 25 % or more |

The only thing I allowed myself to look at before the main run was a check that the code ran (`check`, one individual). That "only one individual" later wrecked H6 (F144).

## Results A: single-joint rig

### The formula fitted, but at first the joints stopped *shorter* than the formula

In the first run, stopping angle / formula came out at 0.06–0.33. **Stopping shorter than the formula is physically impossible.** The cause: I had filled the delay buffer with the state at t = 0, so the servo started braking during the delay (F142). Fixed so that during the delay the stop has not arrived yet (no braking force), and re-ran.

After the fix, on the side where the servo saturates, stopping angle / formula = **1.000–1.071** for every joint and every delay. H1 holds.

One more thing turned up after the fact. On the **slow side** (no delay), the joints stopped up to 3.7× (ankle) longer than the formula, because stopping within the servo bandwidth (10 Hz), {% katex inline %}\approx \omega/(e\,\omega_n){% endkatex %}, takes more angle than full-torque braking. The formula should be read as

{% katex %}
\theta_m = \omega\, t_d + \max\!\left(\frac{I\omega^2}{2\tau},\ \frac{\omega}{e\,\omega_n}\right)
{% endkatex %}

The shorter a joint's stopping time, the more this bandwidth term matters.

### Most of the margin is the delay part

Angle to keep per joint at the nominal speed (degrees):

| Joint (scene) | Nominal speed [rad/s] | Delay 0 | 20 ms | 50 ms | 1.5× speed, 50 ms |
|---|---|---|---|---|---|
| Hip (landing) | 5.0 | 10 | 15 | 24 | 43 |
| Knee (landing) | 9.1 | 5 | 15 | 31 | 50 |
| Ankle (landing) | 4.2 | 0 | 5 | 12 | 18 |
| Toes (landing) | 3.3 | 0 | 4 | 10 | 15 |
| Shoulder + saber | 6.9 | 14 | 22 | 33 | 60 |
| Wrist (radial/ulnar) + saber | 4.7 | 7 | 12 | 20 | 35 |

H2 **failed** (F143). Even for high-inertia joints, at the nominal speed and a 50 ms delay, **the delay part was larger for every joint**. Of the landing knee's 31°, only 5° is braking; of the shoulder + saber's 33°, 14°. When I wrote the prediction I looked only at inertia and never checked the nominal speed.

What follows:

- Cutting the delay from 50 to 20 ms **halves** the landing knee's margin (31° → 15°).
- 1.5× muscle torque only takes it from 31° to 29°.

**To reduce the margin, cut delay rather than add strength.** And the thing with zero delay, **passive structure (ligaments and stoppers)**, is how you move with little margin.

### The stopper-shape trade-off

Next, a joint that runs out of margin and hits a stopper. I built four stopper shapes, each designed so that "hitting at twice the fastest speed the servo can stop ({% katex inline %}\omega_c{% endkatex %}), servo plus stopper stop exactly at the end", then hit them at 2–4× (median over joints):

| Impact speed | Slip clutch (constant force) | Linear spring | Quadratic spring (ligament shape) | Quadratic + damping (last stage's knee ligament) |
|---|---|---|---|---|
| 2× (design point) | 3.0 τ / 1.01 | 6.0 τ / 1.00 | 9.1 τ / 1.00 | 3.9 τ / 0.95 |
| 3× | **used up**, hard end 14.9 τ / 2.10 | 9.5 τ / 1.58 | 16.9 τ / 1.37 | 7.8 τ / 1.37 |
| 4× | used up, hard end 43 τ / 2.27 | used up, 21.6 τ / 2.12 | 25.7 τ / 1.69 | 12.4 τ / 1.74 |
| Rebound | 0.00–0.10 | 0.73–0.85 | 0.75–0.91 | 0.36–0.59 |

(load as a multiple of the joint's limit τ / overrun as a multiple of the designed 20°)

- The **slip clutch** has the lowest load, but its overrun grows with the square of speed. Past 1.5× the design it is used up and then hits the hard end in the worst way (43 τ at 4×).
- The **quadratic spring (ligament shape)** keeps overrun from growing (1.69 at 4×), at the cost of load and rebound.
- **Quadratic spring + damping** was the best compromise past the limit: 12 τ, overrun 1.74, rebound 0.6 at 4×.

A spring that stiffens as it stretches, plus damping, is exactly the J-shaped stress–strain curve and viscoelasticity of a human ligament. The body seems to already hold the answer to this trade-off.

Two things did not go as predicted:

- I predicted the ligament + damping rebound would be under 0.3; it was 0.36–0.59 (F147). The damping acted only in the bending direction, so on the way back the spring energy returned unchanged. Human ligaments and tendons are viscous on the way back too (hysteresis). Damping on return should lower it, but I have not tried it yet.
- "The same curve for every joint after normalisation" (H3) only holds **until the stopper is used up** (F148). Once it bottoms out on the hard end, the end's time constant (an absolute time) enters, and joints scatter by 2× or more. I had not separated the post-bottoming rows when I wrote the prediction.

### Hard ends are worst for joints that stop quickly

The load on hitting a hard end was ≈ {% katex inline %}2I\omega/t_c{% endkatex %} as predicted (median ratio 0.91; 98 % within ±30 % where the conditions hold). For the knee hitting at 5 rad/s:

| End time constant {% katex inline %}t_c{% endkatex %} | 20 ms (MuJoCo default) | 5 ms | 2 ms |
|---|---|---|---|
| Knee load | 225 N·m (0.9× limit) | 1570 N·m (6×) | 4100 N·m (16×) |

**Every earlier stage used the default 20 ms.** Real metal ends are much stiffer, so the earlier results where the toes or knee hit their range ends **underestimate the load** on real hardware. Joints that already stop quickly (ankle, forearm, toes) showed large G even with springs.

![Beyond the limits](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field36_beyond.png)
*Stage 36: (a) margin to stop per joint at 50 ms delay, (b) stopper load and (c) overrun per stopper shape, (d) landings beyond the limit, (e) G on the trunk, (f) the fast squat*

## Results B: the whole body ran out of balance before structure

### Two-foot landing: failed at a third of the predicted height

The movie at the top of this article shows this test.

| Drop height [m] | 0.05 | 0.10 | 0.20 | 0.35 | 0.50 | 0.80 | 1.20 |
|---|---|---|---|---|---|---|---|
| Success (human knee) | 1.00 | 1.00 | 1.00 | 0.62 | 0 | 0 | 0 |
| Success (double-jointed knee) | 1.00 | 1.00 | 1.00 | 0.81 | 0 | 0 | 0 |
| Trunk G (human knee) | 9.3 | 10.9 | 12.0 | 12.9 | 14.3 | 16.3 | 17.5 |

{% katex inline %}h_{50}{% endkatex %} was **0.38 m (human knee) and 0.41 m (double-jointed)**, far from the predicted 0.9–1.3 m (F144).

The cause was procedure. In the pre-run check I looked at one individual, saw it stay up after a 0.8 m drop, and predicted the boundary from that. With 16 individuals, all of them staggered at 0.5 m. The success rule also counted "CoM drifting more than 5 cm" as failure: **staggering counts as failing, even without a fall**. Lesson: never predict a boundary from one individual.

On the other hand:

- **No joint hit its range end** (even at 1.5 m the knee reached 124–128° of 140°). The failures were tilting and CoM drift.
- Trunk G fitted {% katex inline %}\sqrt{h}{% endkatex %} neatly (G = 7.6 + 9.4√h, R² 0.994). **Even a 5 cm drop gives 9 g**, because flat, hard soles connect stiffly all the way to the trunk and everything stops at once.

### One-leg landing: the toes act as a slip clutch

Kuuga's one-leg toe landing had {% katex inline %}h_{50}{% endkatex %} = 0.11–0.12 m (≤ 0.2 m as predicted) and failed by falling: knee and ankle never hit their ends. A **balance limit**.

The interesting part was G. On one leg the toe servo saturates at 60 N·m from 5 cm up; at 0.2 m it stays pinned at its limit for 0.59 s, "giving way". Thanks to that, trunk G was **2.2–4.5 g**, less than a quarter of the two-foot case (9–19 g).

**Toes that give way lower G but break balance; two feet give high G but keep balance longer.** Structure that lowers G (giving way) and structure that keeps balance (stiffness) trade off.

Only for the double-jointed knee without a ligament did the knee hinge hit its end above 0.3 m (25–92 N·m). **With the ligament that went to zero**, backing up last stage's "ligament = over-bending stopper".

### Fast squat: I read it as "cannot brake", but it was gravity

| Time to bottom [s] | 1.0 | 0.6 | 0.4 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| Success (human knee + ligament) | 1.00 | 0.97 | 0.72 | 0 | 0 | 0 |
| Sink below planned bottom (no ligament / ligament) [cm] | 0 | 0 | 0.4 | 0.5 | 15.6 / 10.2 | 19.9 / 12.7 |

Below 0.36–0.37 s it fails; at 0.25 s and faster every individual sank 10–23 cm past the bottom and fell. The ligament cut the sink by about a third, acting as **the last stop when braking falls short**.

At the time I read this as "not enough braking force at the bottom". But later, in side story 13 (Trans-Am), I computed the planned CoM acceleration for the same squat, and **the failure boundary matched exactly where the planned downward acceleration exceeds 1 g** (F164). You cannot go down faster than gravity, so the feet left the floor, the body fell late, and only then braked. Gravity was the limit before braking was. Checking "does the plan ask for more than 1 g?" at prediction time would have shown it at once.

### Softer servos do not lower G

H9 said halving servo stiffness would lower landing G by 25 % or more. It lowered it by **7.5 %** (F145). A softer floor contact: 6.4 %. G was set not by servo stiffness but by the flat sole being rigidly tied to the body. Given that toes giving way on one leg brought G to 2–4 g, **compliance in the heel and sole (pads, an arch)** looks more promising (not tested).

This comparison had its own mistake. I ran the systematic variations at a single timestep (0.5 ms) and compared them with a baseline averaged over two timesteps, so every variation appeared shifted by +4 % (F146). I noticed because "stiffer range end" and "stronger toes" gave **exactly the same value**. **Run systematic variations with the same timestep set as the baseline.**

## Everything that went wrong

| No. | What I did | What happened / why | Lesson |
|---|---|---|---|
| F142 | Filled the delay buffer with the t = 0 state | The servo braked during the delay; stopped shorter than the formula | A physically impossible result is a build error; comparing with the formula caught it |
| F143 | Predicted high-inertia joints are set by braking | At nominal speed the delay won for every joint | Check the nominal speed before predicting |
| F144 | Predicted the boundary (0.9–1.3 m) from one individual | With 16, everyone staggered at 0.5 m | Never predict a boundary from one individual |
| F145 | Predicted softer servos would cut G a lot | Only −7.5 % | G is set by the sole and how stiffly it connects to the body |
| F146 | Ran systematics at one timestep vs a two-timestep baseline | Every variation looked +4 % off | Compare with the same timestep set |
| F147 | Predicted small ligament + damping rebound | 0.36–0.59 | Damping only when bending; real ligaments are viscous on return too |
| F148 | Predicted one curve for all joints after normalisation | Joints scatter once the stopper bottoms out | After bottoming out it becomes a question of the hard end's time constant |
| F164 | Read the fast-squat failure as "cannot brake" (corrected in side story 13) | The boundary is where the plan exceeds 1 g | You cannot go down faster than gravity |

Laid out together, most failures are in **how I wrote predictions and how I compared**, not in the computation. "Predicting a boundary from one individual", "predicting from intuition without checking nominal values" and "comparing under mismatched conditions" are all mistakes that particle-physics analyses prevent by procedure, and I made the same kind in this series' calibration rounds (F4, F13). Knowing the procedure is not enough; it has to be built in as a rule.

## About the errors

- **Statistical**: bootstrap over 16 individuals (2000 resamples, 95 %), about ±0.2 near the boundaries. Boundary heights and times cannot be stated finer than the grid (two-foot 0.35–0.5 m, one-leg 0.1–0.2 m, squat 0.3–0.4 s).
- **Computational**: between timesteps 0.5 and 0.25 ms, 25 % of individuals change verdict at the two-foot 0.35 m point, 0–6 % elsewhere. The rig changes 0.2 % at half the step.
- **Systematic**: the largest is the hard end's time constant (2, 5, 20 ms move the load by 10×). Including eccentric muscle strength (1.5× stronger when braking) cuts the braking part by a third (knee 31° → 29°) but not the delay part. Varying inertia and strength ±20 % gives a 95 % range of, for example, 31 [30, 33]° for the landing knee and 33 [30, 38]° for shoulder + saber.

## Where things stand: stopping is shared between control and structure

1. **Most of the margin is set by delay.** Cutting delay beats adding strength.
2. **Load past the limit is set by the stopper shape.** Ligament shape + damping is the best compromise.
3. **Hard ends are worst for joints that stop quickly** (ankle, forearm, toes). The earlier simulations underestimate those loads.
4. **The whole body hits balance and gravity before structure.**
5. **Giving way (toes) lowers G but breaks balance.** G and balance trade off.

Stopping is a division of labour between delayed decisions (control) and delay-free passive response (structure): **the margin is set by delay, and the load past the limit by the shape of the structure.** That is this round's main answer.

## Next

- A ligament that is viscous on return too (hysteresis), to cut rebound (F147)
- Heel and sole compliance: can two-foot landings lower G and keep balance?
- Re-run earlier range-end hits with realistic end stiffness (2–5 ms)
- Put delay into the whole body and check whether the margin table holds there too

With these "beyond the limit" tools I then looked at **a robot hammer throw**, **Trans-Am and V-MAX**, and **the superhero landing**; the next articles cover them in turn. Finally, deciding which joint brakes and which absorbs across a connected body (stage 37) became the first component of the toolkit.

## References and sources

- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.
- P. de Leva, "Adjustments to Zatsiorsky–Seluyanov's segment inertia parameters," *J. Biomechanics*, 29(9), 1223–1230, 1996 (arm segment ratios).
- Arm strength values as in side story 10 (sources in the table of `docs/29_trinity_weapons.md`).
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`sims/field36_beyond.py`, `docs/31_beyond_limits.md`)
