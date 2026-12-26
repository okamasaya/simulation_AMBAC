---
title: "Can an Ordinary Body Hold Ryuki's Stance, and Can All Might Land from the 10th Floor? (Side Story 16)"
tags: [simulation, physics, python, godot]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F277, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> A side story in the AMBAC series ([entry article](DEVTO_URL_01)). Using a prototype pose-check app built on the toolkit, plus earlier simulations, I checked three poses: **the crouch before Kamen Rider Ryuki's Dragon Rider Kick**, **the leg raise before Kamen Rider Kiva's Darkness Moon Break**, and **All Might's superhero landing** (a follow-up to [11](DEVTO_URL_11)). The versions I got wrong and redid after my own critique are kept, and every failure (F221–F230, ten of them) is included. All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Introduction: what happens *before* the kick

Sometimes the wind-up before a Rider Kick is more interesting than the kick. Ryuki spreads his feet wide and drops his hips deep. Kiva swings his right leg up in a circle from the left and holds it above his head. Cool. But can a human body actually stand in those poses?

Earlier in this series I computed a Ryuki-like squat (stage 35) and the superhero landing (side story 15). Over the last few days I have been turning those checks (is the centre of mass over the feet's support, are the joint torques within limits) into **a desktop app for posing a 3D figure and seeing the answer** (a Godot 4.8 front end plus a Python physics core). This article is one day's record (2026-12-12) of using it on requests from me, the author.

AI helps me with the simulations and the code, so I quote my own requests and critiques as they were. The first request:

> For Ryuki and Kiva, tracking the centre-of-mass shift in the pose before the jump before the kick is fine. Try dropping the hips and swinging the right leg around backwards and up. Let's start with the easy parts.

From there came two rounds of critique, and finally "the conditions that make All Might's hero landing work". Conclusions first:

- **Ryuki's stance (1.1 m between the ankles, hips down near knee height) cannot be made with ordinary joint ranges.** What's missing is **8° of hip abduction and 11° of ankle inversion**. With a performer's ranges, the centre of mass sits near the middle of the support (+4.8 cm margin), and the knees actually carry little.
- **Kiva's leg raise works with the upper body completely still.** All it needs is tilting the stance leg 4–6° to move the centre of mass 4.9 cm. In exchange, **the hip must flex 165°** (an ordinary range is 120°).
- **For All Might to land on three points from the 10th floor (30 m), he needs ground that craters at least 4.35 m deep (yielding at about 0.4 MPa), or bones 7.7 times stronger than a human's.** Almost all the load on the feet; the fist just touches down.
- The biggest lessons: **when borrowing a pose, first turn a photo of it into numbers**, and **decide what to maximise together with the performance constraints**.

## The tool: a pose-check app and the "can it stand" test

The app is a prototype, the first application of the series' physics core (`apps/ambac-app/` in the repository).

- The body is **my own box mannequin** (CC0): 1.75 m, 70 kg, segment proportions and masses from de Leva (1996). No character's shape is modelled; **only the movement pattern is borrowed**.
- **Can it stand** (`check.stand`): with the pelvis kept upright, the lowest point goes on the floor; is the centre of mass, projected down, inside the convex hull of the points touching the floor (soles, heels, toes)? Margin = distance to the hull's edge (negative outside).
- **Can it hold** (`check.hold`): joint torque needed to stay in the pose, divided by its limit.
- For this study I added `--path-keys` (play pose files in order), `--record` (a PNG per step) and `--limits` (swap joint ranges).

The key point is that **the Python search scripts and the app use the same check function**. A pose found in Python and loaded into the app gives the same margin to 0.1 cm (e.g. −9.1 cm / +0.3 cm), so one search-and-look cycle took about five minutes.

The check treats **a sequence of still poses, with no momentum** (quasi-static). There is no controller yet that keeps a free body balanced under gravity (while building the app, every mode I tried fell within 2–3 s = F216). Swing speed and the jump itself are out of scope here.

## What I did 1: the first version (I merged Ryuki and Kiva into one move)

### Reading the request, and the rules fixed first

I read the request as **one move**: drop the hips → swing the right leg back → out to the side → forward and up (it later turned out to be wrong, F226).

- Hips down: hip 40°, knee 60°, ankle 20°, torso 15° forward
- Leg swing: lift the right knee → back → side → swing forward and up (hip 110°)

Two variants:

- **A, as is**: once the hips are down, swing the right leg right away
- **B, shift first**: before the right foot leaves the floor, shift the centre of mass over the left foot (left hip adduction and ankle, torso lean to the left, chosen on a grid to maximise the minimum margin of each segment)

The rules were written before running (where A first leaves the support, predicted at the knee lift; whether B keeps margin ≥ 0 everywhere; stance-leg torque ratios; whether 60 / 80 kg and a 0.5 / 2 cm support tolerance change the answers).

### Results

![A as is (left) and B shift onto the left foot first (right), midway through the forward swing](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai16_kick_prep_en.png)

![A and B in motion](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai16_kick_prep_en.gif)
*The same two versions in motion. When the centre-of-mass dot turns red, it has left the support area.*

| Segment (heading to) | A min. margin | B min. margin | Hardest stance-leg joint on one foot (B) |
|---|---|---|---|
| Hips down | +5.0 cm | +5.0 cm | (two feet) |
| Shift onto left foot | – | +2.7 cm | (two feet) |
| Lift right knee | **−5.4 cm** | +2.7 cm | knee 0.60 |
| Swing back | −6.9 cm | **+0.3 cm** | knee 0.72 |
| Swing to the side | −9.1 cm | +0.3 cm | knee 0.72 |
| Swing forward and up | −9.1 cm | +1.4 cm | knee 0.65 |

- **A leaves the support when the right knee lifts** (as predicted). With the hips down, the centre of mass is midway between the feet, 9.0 cm right of the left ankle and outside the left foot alone (about 7 cm wide).
- **B stands to the end** (min. +0.3 cm). It needs **one extra move: shift the centre of mass 10.5 cm towards the left foot** before going onto one foot. The grid chose tilting both legs 12° to carry the whole pelvis over the left foot.
- Changing body mass and tolerance left the answers identical to 0.1 cm (scaling mass without changing proportions does not move the centre of mass).

This shift may be hard to see in the shows because, with momentum, the body can leave the support for an instant and move on before it falls. That needs a dynamic check.

This version produced three failures (F221–F223, in the table below). **F221 (the pelvis can't tilt)** follows the whole study: the check keeps the pelvis upright, so where a person would tilt the pelvis, the mannequin leans the torso a lot instead.

## What I did 2: separating Ryuki and Kiva, and re-running earlier simulations

I looked at the result and corrected my request:

> For Ryuki, reusing what we did before as is should be fine. Ignore the arms.
> In Kamen Rider Kiva's finisher, Darkness Moon Break, the right leg is raised from the left side in a circle up to head height.
> For All Might's hero landing, please reuse the earlier one as is. I want to verify that it actually worked.

Ryuki and Kiva are different moves (F226). I redid all three separately.

### Kiva (first try): right leg from the left, in a circle, up to the head

Stance (knees 15°) → shift onto the left foot → right leg to low-left → mid-left → high-left → head height. The shift and torso lean were chosen by the same "maximise the minimum margin" grid. Two ranges: ordinary (hip flexion 120°) and flexible (150°).

- Both stand to the end (min. +2.1 cm)
- **With an ordinary range the foot doesn't reach the head** (foot 1.42 m, head 1.67 m). 150° reaches (1.74 m).
- The higher the leg, the more the torso leaned back 15–25° and sideways 5–25°; the head dropped from 1.73 to 1.57 m.

…That torso lean is what the next round of critique hit (F228).

### Ryuki (first try): re-running stage 35's squat as is

Stage 35's Ryuki (feet ±0.20 m apart, toes out 20°, heels raised) run to a 0.33 m bottom (stage 35's deepest success), reporting ankle motion, load and centre of mass:

| Item | Value (0.33 m bottom) |
|---|---|
| Centre-of-mass height | 0.92 → 0.50 m |
| Max knee angle | 139° |
| Ankle (fore-aft) | 15 → 29° (shin tilts forward) |
| Ankle (in-out) | −7 → −27° (close to the 30° range end) |
| Torque / limit (left leg max) | knee 0.96 (the right knee hits its limit), hip abduction 0.31, ankle fore-aft 0.24 |

The knee is the hardest joint, hitting its limit going into and out of the bottom. For the ankle, being near the end of its in-out range matters more than torque.

Reproducibility: all 124 runs of stage 35's depth search **match the record file exactly on MuJoCo 4.0.1**, the version used when it was recorded. On the pinned 4.1.0, pass/fail is identical but the peak knee torque shifts by up to 17 N·m (F225).

### All Might: re-running side story 15's landing as is

![Human and All Might landing](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art14_landing.gif)
*The re-run landings in motion (1/5 speed). Left to right: human on two feet from 1 m, human three-point from 1 m, All Might three-point from 30 m. The simulation starts at contact; the fall is only drawn.*

This was a scare: **on the pinned MuJoCo 4.1.0, the side story 15 script would not run at all** (F224). It set the floor contact attribute `solmix`, which 4.1 no longer reads. When I pinned the dependencies on 2026-12-04, I hadn't re-run side story 15.

On 4.0.1, presumably the version it was recorded with, All Might's 216 runs and the human's 512 runs **match the record files byte for byte**. Side story 15 worked back then. On 4.1+ the script now drops `solmix` with a warning (All Might: pass/fail all identical; human: 2 of 512 flip).

| Case | Side story 15 verdict | Max load / tolerance |
|---|---|---|
| Human, two feet, 1 m | success | ankle 0.69, lumbar 0.68 |
| Human, three-point (knee + fist), 1 m | failure | wrist 2.48, kneecap 2.13 |
| All Might (220 cm, 255 kg), three-point, 30 m | failure (every part) | wrist 25.2, kneecap 20.9 |

From 30 m on three points the body is crushed to the floor within 50 ms of contact. The conclusion (what decides it is where, and over what distance, you stop) stands.

## What I did 3: critique 1, Ryuki is "the stance in the photo"

> I'm going to critique these one at a time. First, the Dragon Rider Kick.

As reference I handed over a link to a video of the actor (on X) and a photo of the stance (reference material is not reproduced here). The video could not be opened from the environment that runs the simulations, so only the photo was used. The stance in the photo: **feet very wide, hips dropped almost to knee height, toes turned out**. Nothing like stage 35's Ryuki (0.40 m between the ankles) (F227). Stage 35 had set the shape as "a deep squat" without looking at any reference.

### Turning the photo into numbers

- Numbers read from the photo (conservatively, because perspective enlarges the feet): **1.1 m between the ankles (0.63 × height), hip height 0.60 m, toes out 45°, torso 10° forward**. Symmetric left/right; arms ignored.
- Motion: rest → feet apart → hips half down → hips down.
- Each key solves the left leg's 7 angles by least squares so that **the ankle position, a flat sole and the toe direction** match; the right leg mirrors it (three initial guesses, to avoid a stiff-knee solution).
- Two ranges: ordinary (hip abduction 45°, ankle inversion 25°) and a "performer" range widened just enough for the photo (60°, 40°).

![Ryuki's stance: ordinary ranges (left) and performer's ranges (right), hips fully down](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai16_ryuki_stance_en.png)

![Moving into Ryuki's stance](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai16_ryuki_stance_en.gif)
*Moving into the stance: ordinary ranges on the left, performer's ranges on the right.*

| Key | Ordinary ranges | Performer's ranges |
|---|---|---|
| Feet apart (1.07 m) | stands +6.8 cm | stands +6.8 cm |
| Hips half down | stands +1.3 cm (hip abduction and ankle inversion at their ends) | stands +7.1 cm |
| Hips down | **falls −3.1 cm** (soles can't sit flat; standing on the outer edges) | **stands +4.8 cm** (hip abduction 53°, ankle inversion 36°) |

1. **The stance in the photo can't be made with ordinary ranges.** Missing: 8° of hip abduction and 11° of ankle inversion. Knees and ankle fore-aft have room to spare.
2. With the performer's ranges the centre of mass stays near the middle of the support; the wide feet make the side-to-side support wider than fore-aft.
3. The biggest loads are hip rotation (0.48) and abduction (0.43); **knees (0.02–0.08) and ankles (≤ 0.12) are small**. Because the knees open in line with the toes, the floor reaction passes close to the knee. Like a sumo shiko or a wide squat, it is held by the inner thighs and glutes.

In stage 35's "Ryuki" the knees hit their limit. The same "drop the hips" **swaps which joints take the load entirely, depending on how wide the feet are**. Misreading the shape means misreading the conclusion.

## What I did 4: critique 2, Kiva's upper body doesn't move at all

> It's a plastic model, but it's the pose with the leg raised before Darkness Moon Break, on one foot with no support. The way you move the right leg isn't wrong, but the upper body doesn't wobble at all as the leg goes up.

As reference I handed over a CG image from the model kit's development. The stance leg (left) is straight, the torso upright, and the right foot almost straight up in front of the body (the foot above the head). My first Kiva leaned the torso 25° back and 25° sideways, so it was wrong.

The cause was clear: **I picked the shift that maximised the minimum margin**. Leaning the torso always adds margin, so it leaned to the edge of the grid (F228). Just standing never needed that much.

So I **fixed the performance constraints first** and searched again:

- Torso and chest lean: 0. Stance knee: 0° (straight).
- Balance only through **the stance leg's tilt** (left hip adduction with the ankle opposite).
- The right leg's path as before (the part I had said was right stays). Final hip flexion 165° (the photo's shape; range widened to 170°).

![Kiva's leg raise: front (left, upper body still) and side (right, hip 165°)](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai16_kiva2_en.png)

![Kiva's leg raise in motion](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai16_kiva2_en.gif)
*The leg raise in motion: front on the left, side on the right.*

| Segment | Min. margin | Highest point of the right foot / head | Stance-leg tilt | Hardest stance-leg joint |
|---|---|---|---|---|
| Shift onto left foot | +7.7 cm | 0.11 / 1.74 m | 4° | (two feet) |
| To low-left | **+1.8 cm** | 0.22 / 1.73 m | 6° | hip abduction 0.28 |
| To mid-left | +2.1 cm | 0.63 / 1.74 m | 4° | ankle fore-aft 0.27 |
| To high-left | +2.6 cm | 1.33 / 1.73 m | 6° | ankle fore-aft 0.31 |
| Above the head | +2.5 cm | **1.83 / 1.73 m** | 6° | hip abduction 0.31 |

1. **It stands to the end with the upper body completely still** (min. +1.8 cm). All it takes is tilting the stance leg 4–6° to carry the centre of mass 4.9 cm over the foot. The head stays at 1.73–1.74 m (the first try sank to 1.57 m).
2. With the leg straight up, its weight sits almost above the hip, so the centre of mass barely moves forward. Only side-to-side balance is needed.
3. In exchange, **the hip must flex 165°** (ordinary range 120°). The pose works because the hip is flexible, not because the upper body compensates.
4. The stance leg carries little (0.27–0.31 of its limits).

My verdict as the author: "we're at the trying stage, this is fine." The wrong versions (the first Kiva, the very first version) are kept in the repository, because side by side they show at a glance that "maximise the margin" makes the upper body lean.

## What made it work

Here is what made the redo succeed:

| Factor | Ryuki | Kiva |
|---|---|---|
| Looked at the real thing and turned the shape into numbers | from the photo: 1.1 m between ankles, hip height 0.6 m, toes 45° (it had been 0.4 m) | from the CG: straight stance leg, upright torso, foot above the head |
| Fixed the performance constraints before searching | flat soles, toe direction, symmetric | torso lean 0, stance knee 0° |
| Solved angles from constraints instead of hand-tuning | 7 angles by least squares (3 initial guesses) | a grid over one quantity, the stance-leg tilt |
| Put joint ranges on the table as assumptions | ordinary (falls) vs performer (stands), naming the shortfall | stated that 165° of hip flexion is needed |
| Didn't change what was already right | arms ignored, as requested | the right leg's path kept |

What both had in common: **with reference material (a photo or CG), a misread shape gets fixed in one round** (both passed on the first try after the critique). The video could not be opened, so screenshots of the key moments helped most.

## What I did 5: the conditions that make All Might's hero landing work

Last, this from me:

> Sure, for an ordinary human body that jump is suicide, but he's a hero... Let's find the conditions, the boundary conditions, needed to make the hero landing work.

The reference photo shows a three-point landing: feet split front and back, sunk deep, right fist on the floor, left arm swung up behind (close to side story 15's "film" style).

### Rules fixed first

- Model: side story 15's All Might (220 cm, 255 kg; bone tolerance at human proportions, scaled by the square of the height ratio).
- Swept: height 10 / 30 m × ground yield pressure 0.3–30 MPa (soft soil to concrete) × maximum crater depth 0.3–3 m.
- **Boundary condition = the smallest bone strength factor k that succeeds.** k ≤ 1 means it works with human bone proportions.
- Prediction: for k ≤ 1 at 30 m on three points, the ground must yield at forces the hand and knee can take, and crater 1 m or more.

### First attempt: sweeping the model as is failed everywhere (F229)

160 runs plus 27 extra (depth 3–8 m, strength ×3–30). **Not a single case reached k ≤ 1**; k ran 3.5–40, and in most the head or pelvis hit the floor.

The cause was the model: side story 15's "crushable plates" sink **separately** under the feet, knee and fist. Force gathered on the knee's plate (the smallest area), the knee alone sank to the depth limit (2.8–7.8 m) and the body tipped forward. This model can't represent the whole body sinking together into a crater. It was no tool for finding the boundary.

### Second attempt: a closed-form bound from force and distance

Stopping at constant deceleration, the mean force is

{% katex %}
F = m\left(g + \frac{v^2}{2d}\right),\qquad v^2 = 2gh
{% endkatex %}

Each contact i takes F × its share (three-point: feet 0.55, knee 0.25, fist 0.20, from side story 15), which must not exceed its tolerance (ankle 8, kneecap 6, wrist 2.5 kN) × (height ratio)² × k. That gives k against d.

![Bone strength vs stopping distance from 30 m](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai16_hero_boundary_en.png)

| Who, style | Height | Stopping distance needed at k = 1 | Mean force | Ground pressure | Bone strength needed to stop in 0.5 m |
|---|---|---|---|---|---|
| All Might, three-point | 3 m | 0.43 m | 19.8 kN | 0.37 MPa | 0.9× |
| All Might, three-point | 10 m | 1.45 m | 19.8 kN | 0.37 MPa | 2.7× |
| All Might, three-point | **30 m (10th floor)** | **4.35 m** | 19.8 kN | 0.37 MPa | **7.7×** |
| All Might, two feet | 30 m | 3.29 m | 25.3 kN | 0.30 MPa | 6.0× |
| Human, three-point | 30 m | 1.88 m | 12.5 kN | 0.37 MPa | 3.6× |
| Human, two feet | 30 m | 1.45 m | 16.0 kN | 0.30 MPa | 2.8× |

### Boundary conditions for the hero landing (10th floor, three-point, All Might)

1. **Stopping distance**: with human bone proportions, **at least 4.35 m**. Bending the legs gives under 1 m, so the other 3.5 m can only come from **the ground giving way (a crater)**. To stop within 0.5 m, bones must be **7.7× the human proportion**. Distance and bone strength are close to inversely proportional.
2. **Ground strength**: the ground must give way first, at the right pressure (**about 0.4 MPa, soft soil or turf**). On asphalt (5 MPa) or concrete (around 30 MPa) the ground wins and the bones break first.
3. **Even sinking**: the three-point shares (0.55 / 0.25 / 0.20) vs the contact area shares (0.79 / 0.09 / 0.12): **too much weight on the knee and fist**. Let the fist just "touch" and take nearly everything on the feet (the first attempt's failure turned out to be the answer).
4. **Muscle strength to hold the posture**: knees and hips must not fold under the ~20 kN the crumbling ground pushes back with. In the first attempt the body folded even at ×3–10 strength.
5. **A gentle onset of force**: this is a mean-force bound. In side story 15's model (human, three-point, 1 m) the first few ms of contact put the wrist at 3.8× the formula (F230). The first contact needs a soft layer (topsoil, soles).

A human (75 kg) from the same 30 m needs only 1.88 m. The bigger the body, the worse it gets (square–cube law, the same conclusion as side story 15). The way the shows draw a big crater makes sense as the answer to conditions 1 and 2.

And condition 4: even if the crater buys the distance, holding the posture against those 20 kN is down to the body. In my own words: "in the end it's muscle. That's what makes a hero."

## Everything that went wrong

| F | What | Why | Lesson |
|---|---|---|---|
| F221 | The pelvis can't tilt, so the torso leans a lot instead | The check fixes the pelvis upright | Pass the pelvis orientation to the check (next step) |
| F222 | I ran trial computations before writing the rules | To set the keys and grid; the prediction was visible there | If you ran a trial, say so and don't call it blind |
| F223 | Swinging the straight right leg back pushed the toes through the floor, making them "support" (margin −24 cm) | The check puts the lowest point on the floor; it can't tell a floor-penetrating pose | Added a bent-knee key first; a warning for points below the floor is needed |
| F224 | Side story 15 wouldn't run on the pinned MuJoCo 4.1.0 | 4.1 doesn't read `solmix`; not re-run when pinning | After pinning versions, run every script once |
| F225 | Stage 35's numbers shift slightly on 4.1.0 (knee torque max up to 17 N·m) | Numbers kept without a version don't reproduce when it changes | Record the version (pass/fail and conclusion unchanged) |
| F226 | I merged Ryuki and Kiva into one move | Read the request as one move shared by both | Ask about each work separately |
| F227 | Stage 35's "Ryuki" had far narrower feet than the real stance (0.40 m vs 1.1 m) | Shape set as "a deep squat" without references | When borrowing a pose, first turn a photo/video into numbers |
| F228 | Choosing the "largest margin" shift leaned the upper body a lot | More torso lean always means more margin, so it went to the grid's edge | Decide what to maximise together with the performance constraints |
| F229 | The crater model couldn't find the boundary (all 187 runs k > 1) | Separate plates per contact; force gathered at the knee | Use one plate (or a soil model) under the whole body |
| F230 | The mean-force bound is only a necessary condition | It ignores the force peak in the first few ms | Read the distances as "shorter than this is impossible" |

The most useful ones are **F227 and F228**. In both the computation ran correctly; **the shape of the question (which pose, searched under which constraints) was off**. Before numerical precision: look at the reference, turn the shape into numbers, write down the performance constraints. I have been fixing the *verdict rules* in advance for a while; this time I learned the *search range and objective* need fixing in advance too.

## About the errors

- **Body proportions and ranges**: de Leva (1996) averages and typical ranges. The "performer" ranges for Ryuki and Kiva are assumptions widened just enough for the photo, not measurements.
- **Reading the photo**: the 1.1 m foot spread read from one photo has perspective error; read conservatively, no left-right asymmetry.
- **Type of check**: a sequence of still poses; no momentum. The possibility that the speed of Kiva's swing or Ryuki's drop lets the body leave the support briefly without falling is invisible here.
- **Hero landing**: a mean-deceleration lower bound (F230), relying on the assumptions of constant ground yield pressure and per-part tolerances from side story 15.
- **Reproducibility**: side story 15 matches its record byte for byte on MuJoCo 4.0.1; differences on 4.1.0 are recorded (F224, F225).

## Where things stand: a pose's "conditions to work" can now be stated in numbers

I can now answer about poses in this form:

- Ryuki's stance: "an ordinary body is **8° short in hip abduction and 11° in ankle inversion**"
- Kiva's leg raise: "the upper body doesn't need to move; **165° of hip flexion** is needed"
- All Might's landing: "**a 4.35 m crater, or 7.7× bones**. And in the end, muscle"

Not "can / can't" but **what is short, and by how much**. For the series' long-term goal (find the limits people respect unconsciously through simulation and keep a physical AI's motion inside them), stating a pose's shortfall in numbers is a first step towards giving it those limits.

One more thing: **with one photo, a misread shape gets fixed in one round.** Then why not read the pose from the photo itself? The same day, I added "from a reference photo" and "from a reference video" to the app. That is the next article ([15](DEVTO_URL_15)).

## Next

- Put **pelvis tilt** into the check (F221). Kiva's stance-leg tilt should become a whole-pelvis tilt.
- A check **with momentum**: a controller that keeps the body balanced under gravity (F216), to look at swing speed up to just before the jump.
- For the hero landing, **a ground model with one plate under the whole body**, to see how far the mean-force bound (F230) is from enough.
- A warning for points below the floor (F223); re-running every script whenever versions are pinned (F224).

## References and sources

- P. de Leva, "Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters," *J. Biomech.*, 29(9), 1223–1230, 1996 (segment proportions and masses).
- *Kamen Rider Ryuki* (2002), *Kamen Rider Kiva* (2008), Kōhei Horikoshi, *My Hero Academia* (Shueisha). **Only the movement patterns are referenced; no character shapes are modelled.** The reference photos, CG and video are not reproduced in the article or repository.
- Side story 15 (superhero landing) and stage 35 (poses and the ligament stopper): article [11](DEVTO_URL_11) of this series and docs/28, docs/35 in the repository.
- Godot Engine 4.8 (MIT), MuJoCo 4.0.1 / 4.1.0 (Apache-2.0).
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`docs/39_kick_prep.md`, `sims/bangai16_kick_prep.py`, `sims/bangai16_ryuki_stance.py`, `sims/bangai16_hero_boundary.py`, `apps/ambac-app/`)
