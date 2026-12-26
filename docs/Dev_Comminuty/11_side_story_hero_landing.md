---
title: "Is the Superhero Landing Really Bad for Your Knees? A Human-Body Model Says It Comes Down to Stopping Distance"
tags: [simulation, python, physics, biomechanics]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F277, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> A side story in the AMBAC series ([entry article](DEVTO_URL_01)). So far I have pushed joints past their limits ([08](DEVTO_URL_08)), thrown a hammer ([09](DEVTO_URL_09)) and computed Trans-Am and V-MAX ([10](DEVTO_URL_10)), and every time **the last limit standing was stopping**. This time: the classic example of falling from a height and stopping in an instant, the movies' **superhero landing** (the three-point landing on one knee and one fist). Predictions were fixed before running; the wrong ones and every build mistake (F169–F180, twelve of them) are included. All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

> **Note.** This is a calculation with a simple (2D) human-body model. It is not accurate enough to judge injuries or to coach anyone. Please don't jump off high places to try it.

## Introduction: where does the impact of a superhero landing go?

In the Avengers films and elsewhere, a hero drops out of the sky and stops with one knee and one fist on the ground. The "superhero landing" is often said to be **"bad for your knees"** (the *Deadpool* film made a joke of it).

Is it true? Here is a model of a human body landing from 1 m.

![The human mock landing from 1 m](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art11_hero_landing.gif)
*Left to right: two feet, the film's three-point landing, and the roll style. Green text means the body holds, red means it does not. Only the three-point landing is red: the wrist takes 2.48 times what it can tolerate (1/5 speed, 75 kg human; the simulation starts at contact, and the fall before it is only drawn).*

The series' conclusion so far is that stopping is the common limit. A superhero landing is **falling from a height and stopping at once**, so it asks directly: where do you stop, and which part of the body takes the load? For a robot, that is the design question of which part should absorb a landing.

Four angles:

1. **Human baseline**: the film's three-point landing against a two-foot landing and a forward roll, from 0.25–10 m
2. **Iron Man**: suit mass and thruster braking just before touchdown. What keeps the person inside alive?
3. **All Might** (*My Hero Academia*): a bigger, stronger body (220 cm, 255 kg). With human bone proportions, how far does it hold? Can the ground take the excess (a crater)?
4. **Deadpool**: assuming everything heals, find **the order things break**. For a robot: designing sacrificial parts (fuses), and which to break first to protect the rest

Conclusions first:

- **The film's three-point landing already exceeds the wrist and kneecap tolerances at 0.25 m.** It is far behind two feet (half survive up to 1.5 m) and a forward roll (1.3 m). The reason: **there is no distance left to sink**.
- **Suit mass does not protect the person inside.** Only touchdown speed does.
- **Thrusters are hurt more by altimeter bias than by delay.** Weak thrust, lit early, is best.
- **All Might loses to the square–cube law and to "muscles pushing on bones".** Stronger is worse.
- **Sacrificial pads are decided by stroke.** 10 cm works; 3 cm works nowhere.

## What I did

### Body: a 2D model with human proportions

Instead of the robot body used so far, I built one from Winter's human segment proportions so that **human loads could be compared with human tolerances**: 1.75 m, 75 kg, sagittal plane (fore-aft, up-down and forward tilt).

- Segments: pelvis and upper body (chest, abdomen, head) joined at the lumbar spine; two legs (front and back); a landing arm (upper arm, forearm, fist) and a raised arm.
- Joint ranges from human range of motion (knee 0–150°, hip −25–130°, ankle −45–30°, etc.).
- **Wobbling masses** (after Gruber et al.): 60 % of the upper-body and thigh mass and 50 % of the shank mass on springs and dampers (15 Hz, damping ratio 0.5): muscle and organs. Without them the ground reaction force was several times too large (F169 below).
- Contact points: soles, kneecap, shin, fist, buttocks, back, head, each with its own contact time constant (feet 20 ms, knee 15 ms, fist 14 ms, body 17.5 ms).
- Isometric muscle limits: hip 250, knee 230, ankle 150, lumbar 250, shoulder 80, elbow 70, wrist 25 N·m. **Braking (eccentric) is 1.4× stronger** (Hill's eccentric property).

### How it stops

In the air the body holds its touchdown pose. It measures **the CoM's sinking speed at touchdown, {% katex inline %}v_0{% endkatex %}**, and plans a constant-deceleration stop:

{% katex %}
d = \min\!\left(d_s,\ \frac{v_0^2}{2a_{cap}}\right),\quad a_{cap} = 3g,\qquad \sigma(t) = \frac{v_0 t - a t^2/2}{d_s}
{% endkatex %}

From low heights it sinks a little; from high ones it uses the full sink {% katex inline %}d_s{% endkatex %} of the landing style. Joints track with PD within the muscle limits; when they saturate, the body sinks deeper than planned (bottoms out).

### Four styles

| Style | Touchdown pose | Final pose | Max sink | Allowed contacts |
|---|---|---|---|---|
| two (two feet) | knee 25°, hip 20°, toes first | knee 135°, hip 110°, trunk 35° | 0.45 m | feet |
| three (three-point, foot first) | front foot only, knee and fist follow | the film's three-point pose | 0.30 m | foot, knee, shin, fist |
| film (the film's three-point) | front foot, back knee and fist touch **at the same time**, in a low crouch (trunk 76° forward, front knee 100°, back knee 140°) | front knee 135°, elbow down to 45° | 0.10 m | foot, knee, shin, fist |
| roll (forward roll) | like two feet, 2 m/s forward | trunk curled forward | 0.55 m | feet, fist, buttocks, back |

### Loads and tolerances

Bone and joint compression is **the joint reaction along the bone axis + the muscle force** (torque ÷ moment arm: hip 6 cm, knee 4.5 cm, ankle 5 cm, lumbar 6 cm, wrist 1.5 cm). Muscles cross joints and press the bones together, so **most of the bone load comes from muscle**. That matters a lot for All Might.

| Site | Tolerance | Range for systematics | Basis |
|---|---|---|---|
| Ankle (distal tibia, heel) | 8 kN | 4–10 | crash-test tibia compression criterion; heel and tibial plafond fracture tests |
| Knee (proximal tibia) | 10 kN | 6–14 | crash-test femur criterion applied |
| Hip (femur) | 10 kN | 7–14 | same |
| Lumbar spine | 9 kN | 5–11 | compressive strength of young adult vertebrae (cadaver tests; drops a lot with age) |
| Wrist (distal radius) | 2.5 kN | 1.6–3.6 | fall-on-outstretched-hand fracture tests |
| Kneecap (direct impact) | 6 kN | 4–9 | knee-to-hard-surface impact tests |

For the spine I also compute the **DRI** (Dynamic Response Index, the spring–damper spine model used for ejection seats; DRI 18 ≈ 5 % spinal injury) from the pelvis's vertical acceleration.

**Success** = from touchdown until 0.1 s after the CoM stops sinking: (1) every site below tolerance, (2) nothing but allowed contacts touches the ground (more than 20 % of body weight), (3) the CoM stops sinking.

### Eight stumbles while building (F169–F176)

This round had **more failures while building than in the main run**.

1. **F169: the body was too stiff and the ground reaction force was several times the literature.** With rigid segments and a 4 ms contact, a 0.5 m two-foot landing gave **26 BW** (26× body weight); the literature says 3–8 BW for 0.3–0.6 m landings. Adding wobbling masses and a 20 ms foot contact gave 4.3 BW at 0.5 m and 4.9 BW at 1 m (this is **tuning**, so it is varied ×0.5 and ×2 in systematics). Later I noticed that MuJoCo had been **averaging** the floor's solref (default 20 ms) with the body's, so I made the floor's solmix small and moved the averaged values (feet 20, knee 15, fist 14, body 17.5 ms) onto the body side.
2. **F170: negative solref (direct spring–damper) with the wrong units.** I meant N/m, but in MuJoCo it is in acceleration units (the effective mass enters), so **just standing gave 45 BW**. Back to the time-constant form.
3. **F171: the CoM velocity `subtree_linvel` was not updated.** Without calling `mj_subtreeVel` it keeps a stale value (0 at the start), so touchdown speed read as 0 and the joint targets never moved. Now called every step.
4. **F172: knee force spikes.** A knee that only resisted bending (damping) didn't bend, giving 14 BW at heel strike. A minimum-jerk path (starting at zero speed) tried to stop abruptly at touchdown, spike again. **A constant-deceleration path σ(t) that starts at the touchdown speed {% katex inline %}v_0{% endkatex %}** finally fixed it.
5. **F173: crushable plates and fuses did not work.** (a) Plate yield made with `frictionloss` sank 30 cm even at 1e7 N because the default friction constraint is soft (20 ms) → 0.5 ms. (b) Body-side fuses (slides in the shin and forearm) had soft range ends and overran their crush length by 5–20 cm; the knee pad's axis was reversed. → All fuses became "a crushable plate per contact point" (a constant-force yield in series is the same on the floor side or the body side).
6. **F174: wrong thruster ignition height.** I wrote the thrust rise-time term as {% katex inline %}v_{in}\tau_r{% endkatex %}, but the net deceleration is {% katex inline %}(a_{th}-1)g{% endkatex %}, so it should be {% katex inline %}v_{in}\tau_r a_{th}/(a_{th}-1){% endkatex %}. Intended 2 m/s at 3 g, got 9 m/s. Thrust-magnitude error also made the hover keep rising, and a delayed closed loop landed at 29 m/s without predicting the delay. Added a speed-holding controller and a prediction that advances the state to now using the commanded-thrust model.
7. **F175: no balance after landing.** After stopping, the pelvis drifted back into a sit, the roll put the head down, and so on; results depended on how good the controller was. → The judging window ends 0.1 s after sinking stops; after that I don't judge (**only how the impact is taken**).
8. **F176: some tolerances and control settings were chosen after seeing numbers.** The lumbar tolerance started at 7 kN, but the muscle term alone (braking limit 350 N·m / 6 cm = 5.8 kN) exceeded it on a 0.5 m two-foot landing. Ordinary people don't break vertebrae jumping off 0.5 m, so I raised it to the young-adult value of 9 kN (range 5–11). Moment arm 5 → 6 cm (within the literature's 5–7 cm). Wrist and lumbar PD softened. **Because these came after the test runs, they were disclosed before pre-registration and their ranges are always reported.**

### Predictions written beforehand

16 people for the human baseline (segment mass ±10 %, strength ×0.8–1.2, touchdown pose ±3°), 8 for Iron Man and Deadpool, one nominal for All Might. h50 = height where half succeed.

- **H1 (order of styles)**: h50: film < 0.5 m, three < 0.5 m, two and roll 1–3 m
- **H2 (film breaks at kneecap and wrist first)**: in ≥ 80 % of film failures, the first site to exceed is wrist or kneecap, within 10 ms of touchdown
- **H3 (two feet break from the bottom)**: for two-foot failures at ≥ 5 m, the first is ankle or knee ≥ 70 %
- **H4 (superhero landing is bad for knees)**: at 1 m, mean film kneecap load ≥ 2× tolerance (12 kN); DRI film > two for all h ≥ 0.5 m
- **H5 (suit mass does not protect)**: the touchdown speed the person survives, v_ok, is the same or one grid step apart for suits of 0, 100, 200 kg
- **H6 (thrust: delay disappears with prediction, altitude error remains)**: closed-loop 95th-percentile touchdown speed changes < 1 m/s for 0–0.1 s delay; stronger thrust is more sensitive to altitude error
- **H7 (All Might: square–cube)**: with human bone proportions, max success height ≤ human; more strength does not raise it; if bones scale with mass, it beats the human
- **H8 (dump it into the ground)**: soft ground eases kneecap and wrist but loads ankle and knee; only 0.3 MPa doubles the max height
- **H9 (Deadpool: sacrificial parts)**: 10 cm knee + fist pads raise film's max height; a 3 cm knee pad is used up at ≥ 2 m; break order kneecap/wrist → lumbar → knee/ankle

## Results

![Superhero landing summary](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai15_hero_landing.png)
*(a) Success per human style (16 people). (b) Film three-point (solid) vs two feet (dashed), load ÷ tolerance per site. (c) Iron Man: DRI of the person inside (dashed: DRI 18). (d) Thrusters from 40 m/s: 95th-percentile touchdown speed (green band: ≤ 6 m/s, survivable). (e) All Might: worst site at 1 m. (f) Deadpool: success per sacrificial pad (8 people)*

### Human baseline: the film's three-point fails even at 0.25 m

The movie at the top of this article shows the 1 m case. The roll is shown for the one simulated second, before it goes all the way over.

| Style | h50 (half survive) | 95 % interval |
|---|---|---|
| two (two feet) | **1.49 m** | [1.41, 1.66] |
| roll (forward roll) | 1.31 m | [1.15, 1.41] |
| three (three-point, foot first) | 0.38 m | [0.35, 0.44] |
| film (the film's three-point) | **< 0.25 m** (0 of 16 even at 0.25 m) | – |

- **Two feet**: up to 1 m, ground reaction 4.5–4.9 BW, worst bone ratio 0.71 (ankle). At 2 m it uses up its sink and the hands touch (bottoming out). At 3 m ankle and knee just exceed (1.01).
- **Film three-point**: only 6–26 cm of sink available. At 0.25 m wrist 1.41 and kneecap 1.18; at 1 m **wrist 2.63, kneecap 2.09 (12.5 kN)**, DRI 13.5.
- **Forward roll**: 0.81 success at 1 m; from 2 m the head or knee hits.
- **Break order** (H2, H3): of 96 film failures at ≥ 1 m, the first site was wrist 54, kneecap 25, lumbar 16, ankle 1 → **wrist or kneecap 82 %, within 10 ms of touchdown 97 %**. Two-foot failures at ≥ 5 m: **100 % ankle first**.

"Superhero landings are bad for your knees" holds numerically (12.5 kN on the kneecap at 1 m). But **the wrist goes first**. In the films the fist is slammed into the ground, and the wrist tolerance (2.5 kN) is less than half the kneecap's.

DRI was film > two from 0.5 to 7 m (10.2 vs 5.4 at 0.5 m), but **at 10 m it reversed, 41.1 vs 47.6** (H4 partly fails). I read it as two feet bottoming out above 2 m, so at great heights they hit just as hard.

### Iron Man: suit mass does not protect the person inside

| Suit | Survivable touchdown speed v_ok | DRI of the person at 6 m/s |
|---|---|---|
| 0 kg | 4 m/s | 18.5 |
| 100 kg | 6 m/s | 18.3 |
| 200 kg | 6 m/s | 18.2 |

A heavier suit only makes the ground force bigger; **the person's pelvis stops at the same rate**. The force the suit itself needs grows with its mass (200 kg at 2 m/s: 58 kN at the knee). Only **touchdown speed** protects the person, and that is decided by how the thrusters are used.

### Thrusters: altimeter bias, not delay

Falling at 40 m/s and braking with thrusters just before touchdown, with altimeter bias σ_h 0.5 m and 5 % thrust error:

| Thrust | Closed loop (delay predicted), 95th percentile | Open loop (delay 0 → 0.1 s) |
|---|---|---|
| 2 g | 5.1–5.5 m/s (ignite at 111 m) | – |
| 3 g | 5.6 m/s (ignite at 58 m) | 13.9 → 19.2 m/s |
| 5 g | 7.6–7.7 m/s | worse by ≥ 5 m/s |
| 12 g | 16.5–17.2 m/s | with delay, 71–92 % never land within 30 s (F179) |

- **Delay (0.1 s) disappears with prediction** (closed loop changes ≤ 0.8 m/s).
- What remains is **altimeter bias**, and the stronger the thrust, the faster the same bias hits. The 95th percentile follows {% katex inline %}\sqrt{v_t^2 + 2\cdot 0.8\,a_{net}\cdot 1.645\,\sigma_h}{% endkatex %} within ±2 % at 3 and 5 g (+24 % at 2 g).
- Only **closed loop at 2 g and 3 g** gets under the survivable 6 m/s. For both the person's G and robustness to altitude error, **weak thrust lit early** is best.

This is the same shape as the earlier side story on sensing error and delay: "bias cannot be removed within one motion; measure it in advance and correct it".

### All Might: square–cube and muscles pushing on bones

220 cm, 255 kg (1.26× height, 3.4× mass). With human bone proportions (tolerance × height ratio squared), two feet at 1 m:

| Condition | Worst site (1 m, ratio) |
|---|---|
| Human, two feet | ankle 0.71 |
| All Might, strength × 1 | lumbar 1.38 (ankle 1.24, knee 1.29) |
| Strength × 3 | ankle 2.86 |
| Strength × 10 | knee 3.27 |
| Bones thick in proportion to mass, strength × 1 | lumbar 0.64 (1 m holds; 2 m fails with hands touching) |
| All Might, film three-point | wrist 4.94 |
| Same, soft ground 0.3 MPa | wrist 4.86 (uses up the 0.38 m hole, F180) |

- The human survives two feet at 1 m; All Might does not.
- Splitting the load: ground reaction alone would give ankle 0.34. **The muscle term is what exceeds** (11.4 kN at the ankle). **The stronger the muscles, the harder they press the bones when braking**, so more strength is worse (strength 1 → 3 → 10: knee 1.29 → 2.37 → 3.27).
- With bones scaled by mass, 1 m holds, but the max height is still the human's 1 m (H7's "beats the human" fails).

### Into the ground: what you save comes back to the legs

The human film three-point at 1 m onto soft soil (0.3 MPa): kneecap 2.09 → 0.25, wrist 2.63 → 1.05, a big relief. But **ankle and knee go from 0.6 to 1.00 (exactly at tolerance)**, because knee and fist sink in and the weight moves onto the front leg. If the hole is shallow it is used up and you hit its hard bottom (F180).

### Deadpool: sacrificial pads are decided by stroke

| Pad | Film three-point max success height (8 people, 50 %) |
|---|---|
| None (plate baseline) | 0 |
| Knee 3 cm | 0 (useless at every height) |
| Knee 10 cm | 0 |
| Fist 10 cm | 0.25 m |
| **Knee + fist + sole 10 cm (all10)** | **0.5 m** (7 of 8 at 0.25 m, 4 at 0.5 m) |

- A 10 cm knee pad (yielding at 4.8 kN) holds the 1 m kneecap to 0.86 instead of 2.09, but at 2 m it is used up and jumps to 3.37.
- The stroke needed grows with {% katex inline %}v^2{% endkatex %}. **From high up, "long distance" beats "strong material".**
- Break order (film, 5 m): **kneecap 2.7 ms → wrist 3.4 ms → lumbar 3.5 ms → knee and ankle 31 ms**, as predicted.

### Verdicts

| Prediction | Result | Verdict |
|---|---|---|
| H1 order of styles | two 1.49, roll 1.31, three 0.38, film < 0.25 m | **Holds** |
| H2 film breaks at kneecap and wrist | 82 %, 97 % within 10 ms | **Holds** |
| H3 two feet from the bottom | 100 % ankle | **Holds** |
| H4 bad for the knees | 12.5 kN kneecap at 1 m ✓; DRI reverses at 10 m ✗ | **Partly** |
| H5 suit mass does not protect | v_ok 4, 6, 6 m/s (adjacent), DRI almost equal | **Holds** |
| H6 delay disappears, bias remains | closed loop ≤ 0.8 m/s change; stronger thrust worse | **Holds** |
| H7 All Might square–cube | fails at 1 m with human proportions ✓; stronger is worse ✓; thicker bones only match the human ✗ | **Partly** |
| H8 into the ground | kneecap/wrist eased, ankle/knee loaded ✓; "2×" could not be judged because of the grid (F177) ✗ | **Partly** |
| H9 sacrificial parts | all10: 0 → 0.5 m; 3 cm useless; break order as predicted | **Holds** |

## Everything that went wrong

| No. | What | Why | Lesson |
|---|---|---|---|
| F169 | 26 BW from 0.5 m with a stiff body | No wobbling mass, 4 ms contact; floor solref averaged with the body's | Human landings are absorbed by wobbling muscle and organs; check how both sides' contact values are mixed |
| F170 | 45 BW just standing | Negative solref is in acceleration units | Check the units of a physics engine's "spring constant" |
| F171 | Stale body velocity | `subtree_linvel` is not updated automatically | Check when each quantity you use is computed |
| F172 | Knee force spike (14 BW) | Damping-only knee / path starting at zero speed | Start the path at the touchdown speed |
| F173 | Fuses not working, axis reversed | `frictionloss` constraint soft, joint range ends soft, knee axis reversed | Model yield as a crushable plate per contact |
| F174 | Landing at 9 m/s, hovering upward | Wrong rise-time term, no delay prediction | Write formulas with net deceleration; remove delay by prediction |
| F175 | Falling after landing | Weak post-landing balance | Narrow the question to taking the impact; fix the window |
| F176 | Some values chosen after seeing numbers | Lumbar 7 → 9 kN, moment arm 5 → 6 cm, softer lumbar and wrist PD | Disclose before pre-registration; report the ranges |
| F177 | All Might and ground grids started at 1 m | Pre-registration design error; no 0.25/0.5 m, so "2×" cannot be judged | Verdict stays ✗, read the 1 m ratios; include the baseline point in the grid |
| F178 | Figure showed no change with mass-scaled bones | The saved ratio always divided by height ratio squared (summary numbers were right) | Use the same quantity in figures and summaries |
| F179 | Thruster 95th percentile was NaN | Some open-loop strong-thrust runs never landed in 30 s | Record the fraction that never lands separately |
| F180 | Soft ground made 2 m (human) and 1 m (All Might) worse | Knee and fist use up the 0.3 m hole | Recorded only; same "bottoming out gives a hard end" as F148 |

Half of this round's failures (F169–F173) were about **how the physics engine handles contact and constraints**. In an instant impact like a landing, the contact time constant, how both sides' values are mixed and how soft a constraint is can multiply the ground force several times. I had to keep doubting the model until the numbers matched the literature. And values chosen **after seeing test runs** (F176) are disclosed, not hidden, and varied over their ranges.

## About the errors

- **Statistical**: h50 95 % intervals as in the table (16 people, 1,000 resamples). Iron Man and Deadpool use 8 people, so success rates come in steps of 1/8. All Might is one nominal person with no statistical error.
- **Computational**: between 0.2 and 0.1 ms steps, the ratios differ by a median 0.12 % and at most 9.3 % (two feet, 7 m, lumbar). No success/failure flips.
- **Systematic** (contact time constant ×0.5/×2, wobbling frequency 10/25 Hz, moment arm ×0.7/×1.3, eccentric factor 1.2/1.8, deceleration cap 2/5 g):
  - contact ×0.5 roughly doubles the film 1 m wrist and kneecap (4.68, 4.12)
  - moment arm ×0.7 raises two-foot ratios by about 30 %
  - **the order of styles (two ≈ roll > three > film) never changes**
- **Tolerance ranges**: at the low end every style has h50 < 0.25 m; at the high end two 1.53, three 0.60, film 0.29, roll 1.31 m. **No reading puts the film three-point above 0.5 m.**
- **2D limits**: no left/right split of legs and arms, no lateral balance, no sliding the knee along the ground. A real film landing is one knee and one hand, so the load is **even more concentrated** than in this calculation (left and right lumped into one).

## Where things stand: it comes down to where, and over what distance, you stop

1. **The film three-point's main problem is that there is no distance left to sink.** It lands already crouched, with 6–26 cm left, and the small-area wrist and kneecap lose within 5–8 ms.
2. **Suit mass does not protect the person inside.** Touchdown speed does.
3. **Thrusters: altimeter bias matters more than delay.** Weak thrust, lit early.
4. **A bigger, stronger body does not raise the height.** Square–cube, plus stronger muscles pressing harder on the bones.
5. **Dump it into the ground and it comes back to the legs.** Shallow holes get used up.
6. **Sacrificial pads are decided by stroke.** 10 cm: 0 → 0.5 m; 3 cm does nothing.

For robots, the design order for "landing low" motions:

1. **Slow down before touchdown** (thrust, prediction; watch bias more than delay)
2. **Long-stroke sacrificial pads** (knee, hand)
3. **Strong actuators last** (the stronger they are, the harder they push the parts that hit)

In terms of the series' long-term goal (giving physical AI the braking humans do unconsciously), "**where to take the stopping distance**" is the answer to "**which body part takes the load**".

## Next

- 3D (left/right legs and arms, lateral balance)
- Sliding on the knee (the film version that skids forward a little as it stops)
- "Natural braking" for a tank-type vehicle: which part gets the stopping distance, seen from the drive side
- Sharing out braking across body parts (in a robot's joints; the next article)

## References and sources

- Works: the *Avengers* films (Iron Man), *Deadpool*, *My Hero Academia* (All Might). Body numbers come from published character settings and are used as subjects for calculation, not to judge the works.
- D. A. Winter, *Biomechanics and Motor Control of Human Movement*, 4th ed., Wiley, 2009 (segment mass ratios).
- K. Gruber, H. Ruder, J. Denoth, K. Schneider, "A comparative study of impact dynamics: wobbling mass model versus rigid body models," *J. Biomech.* 31(5), 1998 (wobbling masses).
- Tolerances are representative values, with ranges, from crash-test criteria (tibia and femur compression) and fracture tests of vertebrae, distal radius and kneecap. Per-site basis and ranges are in `docs/35_hero_landing.md`.
- DRI (Dynamic Response Index): the spring–damper spine model used to evaluate ejection seats (ω = 52.9 rad/s, ζ = 0.224).
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`sims/bangai15_hero_landing.py`, `docs/35_hero_landing.md`)
