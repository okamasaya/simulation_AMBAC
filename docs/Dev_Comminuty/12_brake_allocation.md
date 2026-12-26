---
title: "Stop the Arm and the Elbow That Wasn't Moving Breaks: Sharing Out Braking Across Joints, and How Well We Can Predict It"
tags: [robotics, simulation, python, physics]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F277, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> The AMBAC series continues ([entry article](DEVTO_URL_01)). In "beyond the limits" ([08](DEVTO_URL_08)) I turned the margin a single joint needs to stop into a formula, and in the hammer throw, Trans-Am/V-MAX and superhero landing side stories ([09](DEVTO_URL_09)–[11](DEVTO_URL_11)) the last limit standing was always stopping. This time: **the body is connected, so which joint should brake and which should absorb?** This "sharing out" became the first component of the toolkit. Predictions were fixed before running; the wrong ones (F181–F193, thirteen of them) are all included. All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Introduction: stop the root and the tip gets flung

In "beyond the limits" I confirmed that a joint can stop if it keeps a margin of

{% katex %}
\theta_m = \omega\, t_d + \frac{I\omega^2}{2\tau}
{% endkatex %}

(delay part + braking part). But a real body is connected. **Brake the root joint hard and the joints further out get flung** (the whip effect). Stop the shoulder suddenly and the forearm holding a sword swings outward and straightens the elbow.

So I split the stopping decision into two layers:

1. **L1 (per joint)**: from each joint's spare angle (angle to the range end − θ_m), decide "control stops it / the ligament takes it / it slips / it hits the hard end"
2. **L2 (connected body)**: using the mass matrix {% katex inline %}M{% endkatex %}, choose all joints' braking torques at once by bounded least squares; joints that cannot be satisfied are handed to the absorbing side (ligament, slip)

I built these as toolkit components and tested them on side story 10's **right arm + Flame Saber** (the prop sword from *Kamen Rider Agito*'s Trinity Form, 0.6 kg).

Conclusions first:

- **The main opponent when stopping is a joint that isn't moving on its own.** Brake the shoulder fully and the elbow, which was holding still, is flung straight and runs past its range end.
- **Allocating with the mass matrix greatly reduces the flinging** (elbow overruns 86 → 18–34). But the pre-registered weights that "favour joints close to their range end" threw other joints away and broke the computation.
- **At 2× speed, stopping mid wrist-snap sends the wrist into its hard end no matter how braking is shared.** That is a job for structure, not control.
- **For predicting which joints will overrun, "put in everything you know" mattered more than running the engine.** With stoppers and the planned motion during the delay included, the same-model prediction hits 0.89–0.97. What remains is error in the body parameters.

## What I did

### Arm and motion

- Side story 10's body (65 kg, de Leva segments), right arm with 7 DoF: shoulder (horizontal ad/abduction sy, elevation se, rotation sr), elbow el, forearm pronation pr, wrist (flexion wf, ulnar/radial deviation wd)
- Motion: side story 10's horizontal sweep (sy −80° → +40°, with an ulnar wrist snap). Swing time T = 0.56 s / f (f: multiple of nominal speed)
- MuJoCo, RK4, 0.1 ms step. Control at 1 kHz (the toolkit's target)
- "Stop" is issued at time φT mid-swing; during the delay t_d the arm keeps tracking the plan, then brakes
- Range of motion from the Japanese Orthopaedic Association / Japanese Association of Rehabilitation Medicine measurement standard and others. 20° past each range end there is a **ligament-shaped stopper**, and beyond that a hard end

### Two ways to stop

- **A (per joint, the way so far)**: each joint looks only at its own speed and brakes at full effort
- **C (L2 allocation)**: every step, set a "stopping acceleration" target for every joint (including still ones, so they are not flung) and minimise {% katex inline %}\|W(M^{-1}(\tau - h) - a)\|^2{% endkatex %} within the torque limits. **The pre-registered weights were {% katex inline %}W_j = 1/\max(\text{angle to the end}, 2°){% endkatex %}** (favour joints close to their end)

### Predictions and rules (pre-registered)

Speed f ∈ {0.5, 1, 1.5, 2}, delay {20, 50} ms, stop time φ ∈ {0.3, 0.5, 0.7, 0.85}, 5 bodies (variation in size, mass, strength): 160 conditions. "Overrun" = a (condition, joint) pair that went more than 1° past the range end.

| Prediction | Rule |
|---|---|
| P1 (does L1 predict?) | Jaccard (both / either) between pairs L1 says will overrun and pairs that actually overrun under A ≥ 0.9 |
| P2 (does L2 allocation help?) | C has at least 30 % fewer overruns than A |
| P3 (does L2 predict?) | Jaccard between pairs predicted from L2's first braking step and actual overruns under C ≥ 0.8 |

My gut note said "L1 misses the flung joints (elbow, forearm, wrist), so P1 will fall short".

### One stumble before running (F181)

The first version of A used the diagonal of {% katex inline %}M{% endkatex %} (inertia with the other joints locked) for its gains, and **at 1 kHz it oscillated instead of stopping**. The arm's joints are strongly coupled: the largest eigenvalue of {% katex inline %}M^{-1}\mathrm{diag}(M){% endkatex %} was 4.7, beyond the stability condition (eigenvalue × dt / tc < 2) at a 1 ms step and a 10 ms braking time constant. Switching to {% katex inline %}1/(M^{-1})_{jj}{% endkatex %} (inertia with the other joints free) made it stop, and only then were the predictions registered. Lesson: **decentralised gains from the diagonal of {% katex inline %}M{% endkatex %} can be unstable in discrete time on a strongly coupled arm.**

## Result 1: the elbow that wasn't moving broke most often

![The mock stopping a saber swing midway](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art12_brake_alloc.gif)
*The mock in motion (1/10 speed, nominal body, 1.5× swing speed, 50 ms delay, stop order at half swing). Left: A, each joint brakes on its own. Right: C, braking is shared out. Red balls mark joints past the end of their range. C does not always win; as the results below show, it was worse under some conditions.*

| | A (per joint) | C (L2, pre-registered weights) |
|---|---|---|
| Pairs > 1° past the range end (of 1120) | **278** | **184** (−33.8 %) |
| Pairs hitting the hard end (20° past) | 6 | **38** |
| Runs that diverged | 0 | **7** |

Overruns per joint:

| | sy | se | sr | el (elbow) | pr | wf | wd |
|---|---|---|---|---|---|---|---|
| Overrun under A | 36 | 0 | 18 | **86** | 54 | 4 | 80 |
| L1 prediction | 35 | 2 | 11 | **18** | 26 | 10 | 61 |
| Overrun under C | 43 | 1 | 24 | 18 | 33 | 3 | 62 |

![Stage 37: sharing out the braking](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field37_brake_alloc_en.png)
*(a) Overruns per joint. (b) Overruns per speed. (c) Allocation weights and the worst outcomes (hard-end hits and divergences shown × 10). (d) How well each method predicts which joints overrun (dashed: the 0.8 threshold)*

- **Under A the elbow overran most** (86 pairs, almost all at the fully straight 0° end). In the plan the elbow sits still at 20°. Braking the shoulder fully flings the forearm and saber outward and straightens the elbow. **The whip effect, plain as day.** The ulnar wrist (80 pairs) overruns because it is stopped mid-snap.
- C cut elbow overruns 86 → 18 and forearm 54 → 33. In exchange the shoulder overran more, and **hard-end hits and divergences went up**.
- By speed: at f = 0.5 and 1, C prevented almost all of them (6 → 0, 37 → 2). At f = 2, 139 → 129, almost no change: the torque limits are simply not enough, however you share them.

### Why the computation broke (F182)

In one diverged run, C put −78 N·m into shoulder elevation (se) and dropped the arm from 90° to 1°. As se approaches 0°, the axes of shoulder horizontal ad/abduction and rotation line up (**shoulder gimbal lock**), the mass matrix becomes nearly singular, and MuJoCo reset the state.

The cause was the weights. With {% katex inline %}W = 1/\max(\text{angle to end}, 2°){% endkatex %}, se, far from its end, got a weight of only {% katex inline %}2°/78° \approx 0.03{% endkatex %}, so **the least squares treated se as disposable and used it to stop the other joints**. Weights meant to "favour joints near their end" had become "joints far from their end can be thrown away".

### Verdicts

| | Rule | Value | Verdict |
|---|---|---|---|
| P1 (L1 prediction) | Jaccard ≥ 0.9 | **0.44** (recall 0.49, precision 0.83) | **Fail** |
| P2 (L2 allocation) | ≥ 30 % fewer | **0.34** | **Passes on paper**, but hard ends 6 → 38 and divergences 0 → 7: a failure in substance |
| P3 (L2 prediction) | Jaccard ≥ 0.8 | **0.25** | **Fail** |

- P1: when L1 says "overrun" it is right 83 % of the time, but it misses half of them. Almost all misses are **joints not moving on their own** (68 of the elbow's 86). At nominal speed (f = 1) it predicted none of the 37 overruns (all were flinging).
- P2: the rule counted only overruns, so **making the worst outcomes (hard-end hits, a broken computation) more frequent still counted as a pass.** A failure in how I wrote the rule (F184).
- P3: L2's prediction used only the first braking step and missed flinging caused by later changes in posture.

Systematic variations (0.05 ms step, 500 Hz control, braking time constant 5 and 20 ms, stopper shape) did not change the P1/P3 failures. But **P2 depends strongly on the braking time constant and disappears at 5 ms**. It sits just above the 30 % line and is not robust. While running those variations I had the 500 Hz case advancing physics 2 ms per step with the time step still fixed at 1 kHz (F183; overruns jumped unnaturally from 53 to 13, which is how I noticed and fixed it).

## Result 2: uniform weights, checked on new bodies

Since the weights caused the divergence, I re-ran the same 160 conditions changing only the weights (post hoc, so the P2 verdict stands).

| | Overruns | Reduction | Hard end | Diverged |
|---|---|---|---|---|
| A | 278 | — | 6 | 0 |
| C (1/dist, pre-registered) | 184 | 0.34 | 38 | 7 |
| Cf (1/dist, floor 0.25) | 181 | 0.35 | 31 | 6 |
| **Cu (same weight for every joint)** | **192** | **0.31** | **6** | **0** |

Uniform weights brought hard-end hits back to A's level and divergences to zero (elbow 86 → 27). A floor alone did not stop the divergences.

But I chose Cu after seeing the main bodies, so I confirmed it on **5 new bodies**, writing the rule before running. After F184, the rule now includes the worst outcomes:

- **P2c**: ≥ 30 % fewer overruns, **and** hard-end hits ≤ A, **and** zero divergences

| New bodies | A | Cu |
|---|---|---|
| Overruns | 312 | **208** (−33.3 %) |
| Hard end | 10 | **13** |
| Diverged | 0 | 0 |

**P2c fails** (F185): reduction and divergence pass, but hard-end hits went 10 → 13. **Every hard-end hit, under A and Cu alike, was at 2× speed, and all but one were the ulnar wrist.** Stopped mid-snap, the wrist cannot be held by its maximum torque (9.5–11 N·m) or by a 20° ligament stopper. **Allocation cannot move this; it is structure's job.**

The elbow flinging (the whip effect) still dropped from 90 to 34 on the new bodies. L2's benefit is in **keeping still joints from being flung**.

## Result 3: can we say in advance which joints will overrun?

To use this on a real robot you must say which joints will overrun **before** they do. On another 5 bodies (new seed) I tried prediction methods step by step, each with its rule written before running.

| Prediction | Content | A: Jaccard | Cu: Jaccard |
|---|---|---|---|
| L1 | per joint (ignores flinging) | 0.41 | 0.52 |
| L1w | L1 plus a flinging term (single calculation) | 0.33 | 0.24 |
| Look-ahead, frozen M | run 0.3 s ahead with M, h frozen at the stop | 0.65 | 0.56 |
| Engine look-ahead | clone the MuJoCo state and run 0.3 s ahead | 0.69 | 0.65 |
| + stoppers | add range-end stoppers to the look-ahead (post hoc) | 0.72 | 0.73 |
| + tracking during delay | keep following the plan during the delay (post hoc) | 0.76 | 0.73 |
| **+ both** | (post hoc) | **0.89** | **0.97** |
| + both (nominal model) | body parameters unknown; predict with the nominal body's model (post hoc) | 0.75 | 0.76 |

Every pre-registered rule failed (L1w needed 0.7, the look-aheads 0.8, the nominal model 0.7). What happened:

- **L1w was worse than L1** (F186). It missed fewer (recall 0.47 → 0.61) but cried wolf (precision 0.43): it assumed every joint keeps braking at full effort until all have stopped, overestimating the flinging.
- **The frozen-M look-ahead missed only 10 % but picked the wrong flung joints** (F187). The wrist, which moves on its own, scored 0.93; flung joints 0.2–0.6. I read the cause as "freezing M".
- **But running the engine, so M follows the motion, only added 0.04–0.09** (F189). Most of my reading was wrong.
- Post hoc, adding one at a time what the real runs had and the prediction lacked, **including both the stoppers and the tracking during the delay jumped the score to 0.89–0.97**. When one joint hits a stopper, the reaction travels to the others; during the delay the arm keeps accelerating as planned. The two together were what mattered.
- **With the nominal model (body-parameter error), even both additions give only 0.75–0.76** (F190). Different body values alone cost 0.15–0.2. Closing that gap is the job of the **real-time calibrator** planned for the toolkit (correcting body parameters sequentially from sensor data).
- Even an exact copy of the same model does not reach 1.0. The only difference is when the mass matrix is recomputed in the trial loop versus the adapter. **A yes/no verdict like "more than 1° past?" flips on numerical differences that small** (F191). Predictions should give a depth with its error, not a yes/no.

In short, **what a prediction needs is less the engine itself than "everything you know"**.

## Result 4: how the wrist takes it (undecided)

I also tried whether the stopper shape can remove the 2×-speed wrist hard-end hits (changing only the wrist's ulnar/radial stopper):

| Wrist stopper | A: wrist hard end | Cu: wrist hard end |
|---|---|---|
| Ligament 20° (baseline) | 4 | 3 |
| Slip (constant torque) 20° | **14** | **14** |
| Ligament 40° | **0** | **1** |
| Slip 40° | 3 | 1 |

The rule required at least 5 baseline hard-end hits to judge; these bodies had only 4 and 3, so **it could not be judged** (F188; the previous bodies had 9 and 13, so this varies a lot by body). In the numbers:

- **A 40° ligament almost removed the hard-end hits**
- **Swapping to a constant-torque slip of the same 20° made them 3–4× more frequent**

A slip yields at a constant force regardless of speed, while the ligament has damping proportional to speed. A wrist coming in fast, as at 2× speed, seems to want **a catch that gets stronger with speed** (my reading, not separately tested).

## Result 5: tiny-number failures from packaging it

Turning the allocation into a toolkit component and building "golden vectors" (values used to check that every language gives the same answer) produced two more:

- **F192**: the golden-vector test failed **only on Windows**. The arm's mass matrix and gravity/Coriolis terms differed from Linux in the last digit (1 ulp); the last digit of sin and cos can differ between OSes and math libraries. Outputs agreed within tolerance; the test failed because it compared the stored inputs exactly. **Numerical comparisons now always carry a tolerance.**
- **F193**: in an animation-tool prototype, computing speed from keyframe angles by finite differences and judging with L1 put **a shoulder that wasn't moving** at the opposite range end. Frame-time spacing was uneven in the last digit, a still joint got a speed of ±4.4e-16 rad/s, and **its sign** decided which end to check. Rewriting the difference as "difference of angles" makes a still joint exactly 0.

F191–F193 share one nature: **yes/no decisions flip on tiny numerical differences near their boundary.**

## Everything that went wrong

| No. | What | Why | Lesson |
|---|---|---|---|
| F181 | Per-joint control oscillated at 1 kHz | Gains from the diagonal of M; eigenvalue 4.7 on a coupled arm | Use 1/(M⁻¹)_jj; check discrete-time stability |
| F182 | L2 threw the shoulder away; gimbal lock and divergence | Weight 1/angle-to-end gave a far joint 0.03 | "Priority" weights can mean "discard the rest"; default to uniform |
| F183 | Overruns 53 → 13 in the 500 Hz variation | Physics advanced 2 ms per 1 kHz time step | Derive steps from the control period; distrust unnatural jumps |
| F184 | P2 passed on counts while getting worse | Hard ends and divergence not in the rule | Stopping rules must include "worst outcome not worse" |
| F185 | Uniform weights miss P2c on new bodies | Hard ends 10 → 13, all 2× wrist | Allocation cannot prevent it; structure's job |
| F186 | L1w overestimated flinging | Assumed full braking until all stop | Limit such terms, e.g. to while saturated |
| F187 | Frozen-M look-ahead picked the wrong flung joints | (cause misread; see F189) | Changing the depth threshold doesn't fix it |
| F188 | Too few wrist events to judge | 2× wrist hard ends vary 3–13 by body | Add bodies, then judge again |
| F189 | Engine look-ahead only 0.69 / 0.65 | Real cause: stoppers and tracking during delay missing | Put everything you know into the prediction |
| F190 | Nominal-model look-ahead also short | Body-parameter error costs 0.15–0.2 | Correct body parameters with the calibrator |
| F191 | Exact copy of the model doesn't reach 1 | Yes/no flips on small numerical differences | Predict depth with error |
| F192 | Golden vectors failed only on Windows | Last digit of the mass matrix differs by OS | Always compare with a tolerance |
| F193 | A still shoulder was judged at the opposite end | Sign of an almost-zero speed | Write differences as differences of angles |

The most useful failure is probably **F184**. Stopping does not get better just because "the count went down"; first, **don't make the worst outcomes (hitting the hard end, breaking the computation) worse**. That is now part of the template for every pre-registration.

## About the errors

- **Statistical**: 5 bodies (size, mass, strength variation) × 160 conditions; the main run, confirmation, follow-up and engine look-ahead each used different bodies (seeds 37, 38, 39).
- **Computational**: 0.05 ms step and 500 Hz control do not change the conclusions.
- **Systematic**: the braking time constant (5, 10, 20 ms) swings P2's reduction from 0.00 to 0.40. Changing the stopper to a quadratic spring does not change the P1/P3 failures.
- **Model**: trunk fixed, left arm removed. Arm only; whole-body allocation is not done yet.

## Where things stand: share stopping across three layers

1. **The main opponent when stopping is a joint that isn't moving on its own.** Per-joint decisions (L1) predict only half of it.
2. **Allocating at once with the mass matrix (L2) greatly reduces flinging.** Use **the same weight for every joint** (now the toolkit default; "favour joints near their end" remains selectable, with a warning).
3. **Some things, like a 2×-speed wrist snap, cannot be fixed by allocation.** That is structure's job: a longer ligament, a catch that stiffens with speed, a replaceable part.
4. **Predicting which joints overrun works when you put in everything you know** (0.89–0.97 with the same model). What remains is body-parameter error, where the real-time calibrator comes in.

"Beyond the limits" concluded that "the margin is set by delay, and the load past the limit by the shape of the structure". This round adds: **in a connected body, share stopping in order: braking control (L1, L2) → absorbing structure (ligament) → replaceable part (slip).** It is the first component toward the series' long-term goal of giving physical AI the braking humans apply without thinking.

## Next

- Predict depth with its error instead of yes/no (F191)
- Re-judge the wrist catch with more bodies (F188); a slip that stiffens with speed
- Combine with the real-time calibrator to see how far the nominal-model prediction (0.75) rises
- Allocation for the whole body (trunk twist, legs), not just an arm
- Natural braking for a tank-type vehicle (where to put the stopping distance, seen from the drive side)

## References and sources

- P. de Leva, "Adjustments to Zatsiorsky–Seluyanov's segment inertia parameters," *J. Biomechanics*, 29(9), 1223–1230, 1996 (arm segment ratios).
- Upper-limb strength values after Delp et al., as in side story 10 (sources in the table of `docs/29_trinity_weapons.md`).
- Japanese Orthopaedic Association / Japanese Association of Rehabilitation Medicine, range-of-motion measurement standard (shoulder horizontal flexion/extension).
- Work: *Kamen Rider Agito*, Trinity Form (the Flame Saber prop's size and mass used as the load held in the hand).
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`sims/field37_brake_alloc.py`, `sims/field37_figure.py`, `docs/36_brake_allocation.md`)
