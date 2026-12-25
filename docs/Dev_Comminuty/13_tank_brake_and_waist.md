---
title: "A Tank Can't Stop on a Dime, So What About One Carrying an Upper Body? The Natural Way to Brake, and Giving the Waist a Job"
tags: [robotics, simulation, python, physics]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F273, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> The AMBAC series continues ([entry article](DEVTO_URL_01)). So far the last limit standing has always been stopping ([06](DEVTO_URL_06)). Last time ([12](DEVTO_URL_12)) I shared out braking between the joints of a connected arm. This time I set the legs aside and put **a humanoid upper body on a tracked base (a "tank")** to ask where, in what order, and into what part the recoil should go when it stops (stage 38), and then **give the waist a braking job** (stage 39). Predictions were fixed before running; the wrong ones (F194–F206, thirteen of them) are all included. All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Introduction: hard braking and the "jerk"

In a car, at the moment you stop, your body lurches forward and then rocks back. Good drivers ease off the brake just before the stop to get rid of it.

In earlier studies (hammer throw, Trans-Am and V-MAX, superhero landing, stage 37's sharing out), the limit always arrived at stopping. But a humanoid's legs also support and step while they stop, which tangles the problem. So this time I **set the legs aside and stopped a tracked base** instead, with a humanoid upper body (30 kg) mounted on a waist spring. Not a tank turret: a humanoid whose lower half is tracks.

The question, in my own words, was "natural braking for a tank-type robot". Concretely, which is better, and where is the optimum:

- **braking in the drive unit** (a friction brake on the sprocket: turns energy into heat, can't push backwards, and if strong enough it stops the track, a lock-up), or
- **gentle reverse acceleration** (reverse motor torque following a smooth deceleration plan, with regeneration back to electricity)?

I studied it with three questions prepared earlier: where to stop, in what order, and where the recoil goes.

Conclusions first:

- **The braking limit is not ground friction but tipping forward and the upper body's sway.** Hard braking and maximum regeneration both tipped over before sliding.
- **The optimum is reverse motor torque that "starts firmly and releases over about 1.4 periods of the upper body's sway"** (0.35 g, 1.05 s release, 1.42 m). Same shape as a good driver; safe on 200 new bodies. 98% of the energy goes to regeneration, and the friction brake is not used at all.
- **Using the waist shortens the stopping distance by 30%** (1.31 m → 0.92 m). What helps most is **stiffening** (three quarters of the gain, and it kills the sway). Leaning back is a bonus for hard stops.
- **The waist is not an energy sink; its job is posture and "when the stop can finish".** And when the waist raises the tipping limit, the limit **moves to motor power and ground friction**.

## What I did (stage 38)

### Model

No MuJoCo this time: I wrote my own equations in numpy (to describe track slip and brake stick-slip in detail). Two bodies in the sagittal plane (fore-aft, vertical, pitch), N conditions integrated together as arrays (RK4, 0.5 ms step).

| Part | Model | Nominal values |
|---|---|---|
| Hull | fore-aft x, vertical z, pitch θ | 70 kg, 0.30 m from CoM to ground |
| Suspension | 5 road wheels (evenly spaced over ±0.4 m), push-only spring + damper | 140 kN/m total (6 Hz vertical) |
| Upper body (humanoid) | waist joint φ, spring + damper | 30 kg, CoM 0.35 m above the waist, 500 Nm/rad, damping ratio 0.10 |
| Motor | sprocket torque limit 100 Nm (1000 N), **power limit 1.5 kW** (same for regeneration), 5 ms lag | |
| Friction brake | 200 Nm limit, 40 ms lag, holds once stopped | |
| Track and ground | slip from track deflection (relaxation length 0.05 m), friction from Burckhardt's curve | dry road: peak μ 1.17, 0.76 when locked |

- Initial speed 3 m/s (a human jog). Whole-body CoM height 0.47 m and half contact length 0.40 m, so **the static deceleration at which it tips forward is 0.85 g**, below the 1.17 g friction peak.
- For comparison, a **low turret-type** body (upper body mounted low and stiff; tips at 1.18 g).
- The friction curve borrows the shape from the tyre literature. I have not verified it for rubber tracks, so the systematics vary it.

### Ways to stop

| Name | What it does |
|---|---|
| A hard brake | friction brake at maximum, as a step |
| B constant brake | friction brake at 0.5 g until stopped (jerk at the end) |
| C gentle reverse thrust | motor only, following a cosine plan: 0.3 g peak, 0.5 s onset and release |
| M maximum regeneration | motor only, up to its torque and power limits |
| **D blend (search for the optimum)** | follows a plan (peak a_p, onset T_on, release T_off); motor first, friction brake for the rest |

The controller only uses feed-forward with the nominal mass plus feedback on track speed. Hull speed and slip are not measured.

I scored stopping distance, upper-body sway in the 2 s after stopping (the size of the jerk), waist torque, fore-aft load shift (cop; above 0.9 one end is about to lift), skidding, tipping, and **where the energy goes** (regeneration, brake heat, slip heat, dampers).

### Predictions and rules (pre-registered)

Constraints: no tipping, no skidding, waist ≤ 120 Nm, cop ≤ 0.9, sway ≤ 2°. D is chosen from a grid of 1755 shapes: take the 30 shortest on the nominal body, evaluate them on **50 training bodies**, and pick the shortest that meets every hard constraint on all bodies and the sway limit on ≥ 95%.

| | Prediction | Supported if |
|---|---|---|
| H1 where the limit comes | on a tall vehicle, tipping/waist/sway limit before sliding | D's a_p ≤ 0.6 μmax |
| H2 cost of lock-up (low hull) | where sliding is the limit, locking (A) loses | A's distance ≥ 1.10 × low-hull D, and A does not tip |
| H3 the jerk | at equal distance, a release reduces the sway | sway ≤ 0.5 × B, etc. |
| H4 shape of the optimum | release ≈ 1.5 sway periods (input shaping) | T_off ∈ [1.0, 2.0] T_u, T_on ∈ [0.5, 2.0] T_u |
| H5 confirmation | safe on 200 new bodies, shorter than C, worst case no worse than B | 0 tips/skids, ≤ 1% violations, sway ≤ 2° on ≥ 95%, distance ≤ 0.9 × C |
| H6 who takes it | at the optimum the drive (regeneration) takes it; with lock-up the ground does | regen + heat ≥ 85% (regen ≥ 50%); low-hull A slip ≥ 40% |

Following stage 37's lesson (F184), H5 includes "the worst case does not get worse".

### Four stumbles before running (F194–F197)

- **F194 sign error in the upper body's rotation**: two signs of the waist force moment were flipped; tilting the upper body 2° on a stopped hull made it blow up. Found by running free oscillation at rest. **For multibody equations, run free oscillation at rest first.**
- **F195 soft suspension**: at first I used 3 Hz; under a 0.5 g brake the rear lifted and the forward pitch never stopped, **rotating 190°**. Once the rear lifts, the pitch stiffness halves and loses to the CoM-height instability. I stiffened it to 6 Hz (small tracked vehicles have stiff running gear, so this is probably closer to reality). **The braking limit can come from pitch stiffness before the static tipping deceleration.**
- **F196 low-speed slip regularisation**: slip as a first-order lag of "speed difference / (|v| + 0.05)" left the hull rocking at ±0.3 m/s after stopping, because at low speed the slip sticks at ±1 and friction depends only on the sign. Switched to track deflection (relaxation length).
- **F197 maximum regeneration kept pushing after the stop**: "full reverse torque" accelerated the vehicle backwards and the lag state grew to 1e9. Fixed by handing off proportionally to zero near the stop.

As a check, the low hull's maximum-regeneration stopping distance, 0.698 m, matched the analytic value from the power and torque limits, 0.701 m (−0.4%).

## Result 1 (stage 38): a hard brake tips over before it slides

![The tracked robot stopping in three ways](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art13_tank_brake.gif)
*The computed motion (1/4 speed, nominal body, from 3 m/s). Left to right: A hard brake, B constant 0.5 g, D optimum.*

![Stage 38: natural braking of a tracked robot with a humanoid upper body](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field38_tank_brake_en.png)

| Method | Stopping distance | Sway after stop | Max waist | cop | Tip / skid | Regen | Brake heat |
|---|---|---|---|---|---|---|---|
| A hard brake | — | — | 225 Nm | 1.25 | **tips**, skids | 0 | — |
| B constant 0.5 g | 1.007 m | **12.6°** | 111 Nm | 0.84 | no | 0 | 92% |
| C gentle 0.3 g | 2.301 m | 2.55° | 60 Nm | 0.50 | no | **99%** | 0 |
| M max regeneration | — | — | 285 Nm | 1.25 | **tips**, skids | — | — |
| **D optimum** (0.35 g, T_on 0, T_off 1.05 s) | **1.420 m** | **1.06°** | 78 Nm | 0.65 | no | **98%** | **0** |

- **A and M tip forward.** The tipping deceleration (0.85 g) is below the friction peak (1.17 g), so the braking limit is set **not by ground friction but by fore-aft support (ZMP)**.
- **B stops in 1.0 m, but the upper body swings back 12.6° at the moment of stopping** (orange in panel (a)). The rear wheels nearly lift (cop 0.84) and the hull rocks backwards after stopping.
- **C is gentle but takes 2.3 m and still leaves 2.55° of sway**, because its 0.5 s release is shorter than the upper body's sway period (0.76 s when mounted on the hull).
- **D stops with reverse motor torque alone and never uses the friction brake**: 0.35 g × 110 kg × 3 m/s = 1.13 kW fits inside the 1.5 kW power limit.

Panel (b) maps the 1755 shapes. The reasons for failing a constraint: sway 667, waist 129, tipping 17, cop 5, **skidding 0**. Not one shape failed because of sliding.

### The pre-registered selection found no optimum (F198)

Evaluating the 30 shortest nominal shapes on the 50 training bodies, every hard constraint held, but the best share of bodies with sway ≤ 2° was 94%, short of 95%. The shortest nominal shape (0.45 g, 1.19 m) sits right on the sway limit, and a slightly different body crosses it. **The robust shapes were further down the nominal ranking.**

So I changed the selection **after the fact** (screen on the first 10 training bodies, then pick from the top 30 survivors on all 50 with the same rule). 14 of 30 passed, and the shortest was **D = (0.35 g, T_on 0, T_off 1.05 s)**. The top ones all cluster at a_p 0.30–0.40 g and T_off 1.05–1.80 s. Confirmation then fixed this D and used new bodies.

### Even the low hull tipped (F200)

H2 predicted that on a low turret-type hull sliding would be the limit and locking would lose. Instead **the low hull also tipped under a hard brake** (pitch −39°). Its static tipping deceleration, 1.18 g, is almost the friction peak, 1.17 g, and the friction peak before lock-up, pitch overshoot and the upper body falling forward added up. The premise broke, so H2 is "not supported".

### I compared the jerk the wrong way (F199)

For H3 the plan was B′, friction brake only with a release (T_off = 1.5 T_u), with a_p tuned so the distance matched B. But with T_on = 0 and T_off fixed, the plan's deceleration is set by v0 / (T_off/2), so **raising a_p could not bring the distance below 1.033 m**. I picked the wrong variable to tune.

The closest B′ is +2.6% in distance with 6.28° of sway (0.499 × B) and waist and cop no worse than B. The numbers point the predicted way, but "equal distance" is not met, so no verdict. The sway only halves because **the step onset starts a sway at the beginning of braking that is still there at the stop.**

### Confirmation: 200 new bodies

| Method | Mean distance [95%] | Mean sway | Sway ≤ 2° | Tips | Waist > 120 | Worst sway | Worst waist |
|---|---|---|---|---|---|---|---|
| **D** | **1.436 m [1.401, 1.470]** | 0.97° | **98%** | 0 | 0 | 3.35° | 101 Nm |
| B | 1.033 m | 11.7° | 0% | **2** | 68 | 24.4° | 182 Nm |
| C | 2.321 m | 2.40° | 26% | 0 | 0 | 4.26° | 81 Nm |
| A | — | — | — | **200** | 200 | — | — |

D's mean distance is **0.62 × C**. It is 0.40 m longer than B, but B exceeds 2° of sway on every body, exceeds the waist limit on 34%, and tipped two bodies (panel (d)).

### Verdicts (stage 38)

| | Verdict | Basis |
|---|---|---|
| H1 | **supported** (D chosen post hoc) | a_p 0.35 g = 30% of μmax; no shape failed by skidding |
| H2 | **not supported** | the low hull's A also tipped (F200) |
| H3 | **undecidable** | could not match the distance (F199); numbers point the predicted way |
| H4 | **half supported** | T_off 1.05 s = 1.38 T_u is in range; T_on is 0, out of range (F201) |
| H5 | **supported** | 0 tips/skids/violations, sway ≤ 2° on 98%, distance 0.62 × C, worst cases better than B |
| H6 | **half supported** | D: regen 98%, slip 1.2%, waist 0.3%; low-hull A: slip 3.9% (F202) |

H4's onset missed (F201) because the constraints only covered sway after the stop and the waist torque. Sway at the start of braking (−9°) was allowed, so a firm step onset won on distance. **The shape of the optimum is decided by which constraints you choose.** If you also dislike sway during braking (carrying a cup, aiming), the onset needs shaping too.

H6's A missed (F202) because the vehicle tipped before the ground could take over. Sliding only dominated in the "soft soil" systematic, where it did not tip. **At this size the vehicle tips before the ground takes the load.**

### Systematics: D met the constraints everywhere

With D fixed, I varied the road (wet, soft soil), relaxation length, rolling resistance, suspension stiffness, the mass the controller assumes (±20%), feedback gain, and initial speed 2 / 4 m/s. **D met the constraints in every case**, with distance spread −1.8% to +5.9% (excluding speed). Since the ground is not the limit, **the optimal shape hardly depends on the ground type**. B, on the other hand, tipped with soft suspension (F195 again) and swayed 19° with +20% assumed mass. At 4 m/s D sits exactly at the 1.5 kW power limit.

### Stage 38 summary

1. Stopping hard with the friction brake is bad: a tall vehicle tips, and even a constant brake jerks 12°.
2. Gentle reverse acceleration is safe but long.
3. The optimum "starts firmly and releases over about 1.4 sway periods". The braking strength is capped by tipping and the waist (only 30% of friction is used), and **the time shape is set by the upper body's sway period**.
4. 98% of the energy is taken by the drive (regeneration); the ground just transmits force. The friction brake is for exceeding the power limit and for holding after the stop.
5. The waist takes almost no energy (0.3%) yet **decides when the stop can finish**.

Point 5 is the next stage's question. When people brake, they straighten up (lean back) and brace. **If the waist is used actively, how do the braking limit and the end of the stop change?**

## What I did (stage 39): giving the waist a braking job

Hull, tracks, motor and brake are unchanged from stage 38; only the waist changes.

| Name | Waist |
|---|---|
| W0 passive | spring 500 Nm/rad, damping ratio 0.1 (same as stage 38) |
| W1 stiffen | servo: 2000 Nm/rad, damping ratio 0.7, 120 Nm limit |
| W2 lean back | W1 with target φ_r = atan(a_ref / g) (the angle at which the upper body balances under deceleration a_ref, capped at 25°) |
| W2L lean back early | W2 using a_ref 0.15 s ahead (like bracing just before braking) |

a_ref is the deceleration plan (known to the controller); the actual deceleration is not measured.

Stage 38's failures went into the pre-registration:

- **Against F198**: don't select on the nominal body; **evaluate on all 20 training bodies from the start**. 297 shapes × 4 waists. A waist's best is the shortest shape meeting the hard constraints on all 20 and the sway limit on ≥ 19.
- **Against F199**: keep duplicate plans in the grid and deal with them when reading results.
- **Against F201**: keep stage 38's constraints and change only the waist (so results compare).

Predictions: H1 the waist shortens the distance by ≥ 20%; H2 it allows harder braking (a_p ≥ 0.5 g); H3 stiffening alone is not enough (W1 ≥ 1.10 × lean back); H4 leaning early shortens it another 5%; H5 safe on 200 new bodies, worst case no worse than passive; H6 the waist is not an energy sink (waist work ≤ 15%, regen + heat ≥ 85%).

In the pre-run check, a hard 0.9 g brake tipped W0 and W1, W2 stopped in 0.82 m (but with 17.6° of sway), and W2L brought the sway down to 2.06°.

## Result 2 (stage 39): stiffening helps most; leaning back is the bonus

![The tracked robot stopping with three waists](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art13_tank_waist.gif)
*The computed motion (1/4 speed, nominal body, each with its own best braking). Left to right: W0 passive, W1 stiffened, W2L lean back early.*

![Stage 39: the waist during braking](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field39_tank_waist_en.png)

### Best on the 20 training bodies

| Waist | Best shape (a_p, T_on, T_off) | Mean distance | Shapes passing (of 297) |
|---|---|---|---|
| W0 passive | 0.4 g, 0, 1.20 s | 1.317 m | 56 |
| W1 stiffen | 0.5 g, 0, 0.75 s | 1.017 m | 172 |
| W2 lean back | 0.7 g, 0.15, 0.60 s | 0.977 m | 157 |
| **W2L lean back early** | **0.8 g, 0.15, 0.60 s** | **0.918 m** | 167 |

The passive best landed right next to stage 38's D (only the training bodies differ). Stiffening the waist triples the number of passing shapes, 56 → 172: **the freedom in how to stop widens.**

### Confirmation: 200 new bodies

| Waist | Mean distance [95%] | Mean sway | Sway ≤ 2° | Tips / skids | Worst sway |
|---|---|---|---|---|---|
| W0 passive | 1.312 m [1.282, 1.342] | 1.28° | 94.0% | 0 | 5.36° |
| **W1 stiffen** | 1.013 m [0.989, 1.037] | **0.42°** | **97.5%** | 0 | 2.34° |
| **W2L lean back early** | **0.915 m [0.900, 0.931]** | 1.68° | 94.5% | 0 | 2.15° |

- **Stopping distance 1.31 m → 1.01 m (stiffen) → 0.92 m (lean back)**; the usable deceleration rises 0.4 g → 0.5 g → 0.8 g.
- **Of the 0.40 m gained, 0.30 m comes from stiffening alone**, and stiffening also gives the smallest sway (0.42°). Leaning back buys another 0.10 m but eats the sway margin (1.68°).
- The 95% intervals of W2L and W1 do not overlap.

### Where the energy goes

| Waist | Regen | Friction-brake heat | Slip | Absorbed by waist servo | Put in by waist servo |
|---|---|---|---|---|---|
| W0 | 97.9% | 0 | 1.4% | — | — |
| W1 | 97.1% | 0.1% | 1.8% | 0.5% | 0.1% |
| W2L | 84.2% | **14.1%** | 3.6% | 3.1% | 5.6% |

(W2L's servo puts energy in, so the total exceeds 100%; panel (c).)

- **The waist is not an energy sink.** Servo work totals 9%, and it puts in more than it absorbs. What the waist takes on is **posture (where the CoM is) and the time at which the stop can finish.**
- At 0.8 g, 0.8 × 9.8 × 110 × 3 ≈ 2.6 kW **exceeds the motor's 1.5 kW limit, so the friction brake takes 14%** (0% in stage 38). The limit has moved to the next part.

### Verdicts (stage 39)

| | Verdict | Basis |
|---|---|---|
| H1 waist shortens | **supported** | 0.915 m = 0.70 × passive (≤ 0.8) |
| H2 limit rises | **supported** | a_p 0.8 g |
| H3 stiffening not enough | **supported (barely)** | W1 = 1.108 × W2L (≥ 1.10), but three quarters of the gain came from stiffening alone |
| H4 leaning early | **supported** | W2L = 0.940 × W2 |
| H5 confirmation, worst case | **not supported** | 0 tips/skids/violations, worst cases better than passive, but sway ≤ 2° on **94.5%** (one body short, F203) |
| H6 waist's share | **supported** | waist work 8.7%, regen + heat 98.3%, time at servo limit ≤ 0.10 s |

### Systematics: waist stiffness, and leaning too far

| Varied | W2L distance | Sway | Constraints |
|---|---|---|---|
| nominal | 0.895 m | 1.74° | ✓ |
| servo stiffness 1000 / 4000 Nm/rad | 0.891 / 0.900 m | **3.10** / 0.87° | ✗ / ✓ |
| servo limit 80 / 200 Nm | 0.890 / 0.899 m | 1.28 / 1.93° | ✓ / ✓ |
| lean cap 15 / 35° | **0.887** / 0.914 m | **1.16** / 1.88° | ✓ / ✓ |
| wet road | 0.930 m | 1.94° | ✓ |
| soft soil | 1.134 m | 2.31° | **skids**, ✗ |
| assumed mass ±20% | 0.869 / 0.932 m | 1.66 / 1.72° | ✓ / ✓ |
| initial speed 2 / 4 m/s | 0.585 / 1.433 m | 1.49 / 1.36° | ✓ / ✓ (friction brake 26% at 4 m/s) |

- The waist needs **about 2000 Nm/rad of stiffness or more** (at 1000 the sway exceeds 3°). An 80 Nm torque limit is enough.
- **Capping the lean at 15° improved both distance and sway** (F204).
- **On soft soil it skidded** (F206). The passive W0 still meets the constraints on soil.

## Everything that went wrong

| F | What | Why | Lesson |
|---|---|---|---|
| F194 | upper-body equations blew up | two signs of the waist force moment flipped | run free oscillation at rest first |
| F195 | rotated 190° at 0.5 g | soft suspension; pitch stiffness halves once the rear lifts | braking can be limited by pitch stiffness first |
| F196 | kept rocking after the stop | slip stuck at ±1 at low speed | write slip with track deflection (relaxation length) |
| F197 | max regeneration kept pushing backwards | reverse torque not cut near the stop | hand off proportionally to zero near the stop |
| F198 | no candidate under the pre-registered selection | picking the shortest nominal shape picks edge cases | evaluate on a population from the start (same root as stage 37's F184) |
| F199 | H3 could not match the distance | with T_on = 0, a_p has no effect | tune the variable that actually moves the output |
| F200 | the low hull also tipped | static margin falls short by the dynamic overshoot | the margin for stopping needs a dynamic term (as in stage 36's margin formula) |
| F201 | optimal onset was a step (predicted: shaped) | constraints only covered sway after the stop | the optimal shape depends on the constraints chosen |
| F202 | ground did not take the load even with lock-up | it tips before sliding continues | at this size it tips before the ground takes over |
| F203 | sway ≤ 2° on 94.5% at confirmation | training pass line (19/20) equalled the confirmation line (95%) | select with a stricter line in training than in confirmation |
| F204 | lean amount not optimised | fixed at atan(a/g); 25° at 0.8 g is too much | choose the lean amount together with the shape |
| F205 | leaning back pushes the hull forward (3.0 → 3.17 m/s) | reaction to internal motion (same as AMBAC in space) | don't start leaning before braking |
| F206 | skidded on soft soil | raising the tipping limit moved the limit to ground friction | estimate ground friction and set the deceleration from it |

The failure that taught the most is **the pair F198 and F203**. Stage 38 showed that "best on the nominal body is not best on a population", and stage 39 then selected on a population, but **with no margin on the pass line it still picked edge cases**. Choosing robustly takes not just "evaluate on a population" but also "select more strictly than you confirm"; that lesson took two stages.

F205 is my personal favourite. Leaning the upper body back pushes the hull forward by reaction, so right after braking starts the vehicle **speeds up a little**. AMBAC, the starting point of this series (changing attitude by the recoil of swinging limbs), showed up on the side that gets in the way of stopping.

## About the errors

- **Statistical**: confirmation on 200 new bodies (seed 138 for stage 38, 139 for stage 39); means with 95% intervals from 2000 bootstrap resamples. Stage 38's D distance interval is ±2.4% wide.
- **Numerical**: halving the step changes stage 38's D distance by 4.7e−8 and stage 39's W2L distance by 1.2e−6 (relative). Energy residual at most 0.26% (stage 38's B). Analytic check −0.4%.
- **Systematic**: as in the tables above; descriptive only, not used for verdicts.
- **Model**: two bodies in the sagittal plane only; no lateral sway or turning. The track friction curve borrows a tyre shape. The upper body is one rigid body; the arms don't swing.

## Where things stand: the braking role moves from part to part

Putting the two stages together:

| Role | What took it on the tank | Humanoid counterpart |
|---|---|---|
| Stopping energy | reverse motor torque (regeneration, 98%) | eccentric work of the supporting leg joints (absorbing at knee and ankle) |
| Backup when power runs short, holding after the stop | friction brake | ligaments, stoppers, joint locking (the role from stages 35 and 37) |
| Cap on braking strength | fore-aft support (contact length, ZMP) | foot length and stepping (step out to widen the support) |
| When the stop can finish | upper body's sway period → shortened by stiffening the waist | co-contraction of the trunk muscles (bracing) |
| Bonus for hard stops | leaning the waist back (0.15 s early, up to about 15°) | straightening up / leaning back when braking |

And **when one part is made stronger, the limit moves to the next one.** Raise the tipping limit with the waist and next comes motor power (the friction brake takes 14%), then ground friction (skidding on soft soil). For the series' long-term goal (giving physical AI the braking that people apply unconsciously), **which part gets a braking job has to be decided together with where the limit moves next.**

F206 became a concrete job for the planned real-time calibrator (a tool that keeps correcting body and environment values from sensor readings): once the waist allows hard stops, **estimate the ground's μ and match the deceleration to it.** A shape chosen on a dry road skids on soil.

## Next

- Re-select the lean amount together with the deceleration shape (F204); use a stricter training pass line (F203)
- Combine with ground-μ estimation to match the deceleration to the ground (F206, an example for the calibrator)
- The optimum when sway during braking is also constrained (shaping the onset, F201)
- **Move to a humanoid (two legs) running and stopping**: stiffen and straighten the trunk, share the absorption between leg joints, step out to widen the support

## References and sources

- M. Burckhardt, *Fahrwerktechnik: Radschlupf-Regelsysteme*, Vogel Verlag, 1993 (friction vs slip curve).
- Z. Janosi, B. Hanamoto, "The analytical determination of drawbar pull as a function of slip for tracked vehicles in deformable soils," *Proc. 1st Int. Conf. on Terrain-Vehicle Systems*, 1961 (tracks on soft soil).
- J. Y. Wong, *Theory of Ground Vehicles*, Wiley (tracks and terrain).
- H. B. Pacejka, *Tire and Vehicle Dynamics*, Butterworth-Heinemann (relaxation length).
- D. Karnopp, "Computer simulation of stick-slip friction in mechanical dynamic systems," *J. Dyn. Sys., Meas., Control*, 107(1), 100–103, 1985 (brake stick-slip).
- N. C. Singer, W. P. Seering, "Preshaping command inputs to reduce system vibration," *J. Dyn. Sys., Meas., Control*, 112(1), 76–82, 1990 (input shaping).
- M. Vukobratović, B. Borovac, "Zero-moment point — thirty five years of its life," *Int. J. Humanoid Robotics*, 1(1), 157–173, 2004 (ZMP).
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`src/ambac/tank_brake.py`, `sims/field38_tank_brake.py`, `sims/field39_tank_waist.py`, `docs/37_tank_brake.md`, `docs/38_tank_brake_waist.md`)
