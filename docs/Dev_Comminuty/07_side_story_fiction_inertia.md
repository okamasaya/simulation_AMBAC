---
title: "Testing a Cyber Formula Lifting Turn and a D-LIVE!! Monorail Landing with Physics: Stop, Catch, Don't Rotate"
tags: [physics, simulation, python, robotics]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F273, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> A side story in the AMBAC series. Starting from Gundam's AMBAC (changing your attitude through the reaction of swinging your arms and legs), I have been asking what CPU-only simulations, with no real robot and no GPU, can tell us about physical AI ([entry article](DEVTO_URL_01)). Last time I reached the conclusion that **in a world with inertia, stopping is the key** ([previous article](DEVTO_URL_06)). All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

> This time I test that conclusion on **famous scenes from fiction**. When a work publishes official specs, or uses real machines with published specs, its scenes can be checked with physics.

## Introduction: fiction has "official specs"

Last time's conclusion was that stopping is harder than moving fast. So how do the famous inertia-control scenes in fiction hold up? Two came to mind.

- **The lifting turn of ν-Asurada AKF-0** in the anime *Future GPX Cyber Formula SAGA*. The car bounces a tyre off the kerb to lift itself, uses its effect fans to turn in mid-air, and lands facing the corner exit.
- **The airliner landing in Ryoji Minagawa's manga *D-LIVE!!*, volume 10 (episode 31).** The airliner will explode if it lowers its landing gear, and also if a wing touches anything. It is put down **in the gap between two Tokyo Monorail trains running side by side in the same direction**, then stopped on a 1 km straight. The story calls it a feat of collaboration between the hero (a "multi-driver" who can drive anything) and a railway specialist.

At first I thought the lifting turn belonged to Super Asurada AKF-11, but it is ν-Asurada AKF-0 from *SAGA*. The official site lists its specs.

| ν-Asurada AKF-0 (official) | Value |
|---|---|
| Length × width × height | 4,701 × 2,493 × 942.7 mm |
| Vehicle mass | 461 kg |
| Maximum power | 2,160 PS (1.59 MW) |
| Top speed | 685 km/h + α |
| Layout | 6 wheels (6WDS) |

The *D-LIVE!!* aircraft is a Bombardier CRJ200LR (length 26.77 m, span 21.18 m, fuselage diameter 2.69 m, wing area 48.35 m²). The trains are Tokyo Monorail sets. The story uses the 2000 series, whose specs I could not find, so I used the 10000 series instead (6 cars, 93.6 m, 141.9 t, top speed 80 km/h, emergency deceleration 4.5 km/h/s). Both have published real-world specs.

> Sections 2 and 3 use numbers I assumed while I could not remember the story's details. I later bought volume 10 again, checked the actual numbers, and redid the calculation in section 4. I kept the results of 2 and 3 for comparison.

Quantities that are not published (fan thrust, wheel inertia, tyre friction, friction between the aircraft skin and the train body, roof equipment height and so on) get a **nominal value and a range**, and are varied by Monte Carlo.

## What I did

The approach is the same as always.

- **Python + NumPy only** (no MuJoCo this time; I wrote the rigid-body equations myself). A few minutes to 20 minutes on a CPU.
- **Pre-registration**: the hypotheses and the rules for judging them are committed to Git as documents and scripts before running. Hypotheses that failed are reported.
- **Error evaluation**: statistical (200 Monte Carlo draws), computational (halving the step, agreement with hand formulas), systematic (varying the assumptions).

### 1. Lifting turn: you can change the heading in the air, not the velocity

First case: lift off at 144 km/h, turn 90° in 0.5 s, **stop the rotation**, and land. Against the car's yaw inertia (0.75 × a uniform box, 931 kg m²) this needs 23 kN·m of torque. With two fans, one at the front and one at the rear, blowing sideways in opposite directions:

- **Fan power is 1.6 times the engine's 2,160 PS** (1.2–2.2 times in the Monte Carlo). Total thrust is 2.6 times the car's weight.
- If you let the **tyres stop the rotation on landing** instead (accelerate only in the air), the fans need only 0.55 times the engine power. But a tyre that is sliding sideways produces almost no moment to stop the rotation, and the car **spins almost a full turn (322°)**.

![Lifting turn](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai11_lifting_turn_en.png)

![Top view of the car turning in the air and landing](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art07_lifting_turn.gif)
*The computed motion from above (1/4 speed). Left: turn 45° and stop the turn before landing. Right: turn 90° by accelerating only. Green is the direction you want to go; red is the path actually taken.*

A hidden effect was the **gyroscope of the wheels**. The six wheels rolling forward carry angular momentum pointing left (582 N·m·s at 144 km/h). Turning the car crosses that with the yaw rate and **rolls the car 45° toward the outside of the turn**.

- Braking the wheels right after lift-off cuts the roll to 2.6°, but the angular momentum does not disappear. It moves into an **11° nose-down pitch** (the same as braking the rear wheel of a motorbike in a jump).
- The cheapest fix is to cancel the roll torque with the fans (17% of the yaw torque).

And the main point: **turning the heading in the air does not turn the velocity.** Even if the car lands facing the exit, it keeps moving in the old direction. Land at 144 km/h with the heading turned 45°, and the car drifts **17 m to the outside** before the side slip dies out (the track is 14 m wide). Turning the velocity itself by 90° in the air would need a sideways force of **11.5 times the car's weight**.

Finally I compared section times through a 90° corner and a 180° hairpin, ideal racing line versus lifting turn (point mass, friction circle, downforce, power limit).

| Corner | Ideal line | Lifting turn | Difference (60 Monte Carlo draws) |
|---|---|---|---|
| 90° | 6.27 s | 6.54 s | +0.30 s (+0.23 to +0.39) |
| 180° | 8.54 s | 8.77 s | +0.14 s (+0.09 to +0.25) |

**The lifting turn was slower in all 60 draws.** While airborne the car can neither turn nor brake. My prediction that it would be faster in a hairpin by jumping across the inside failed (F133). I think the move pays off in the story **not in time but in being able to use a line the rival is not blocking** (overtaking).

### 2. D-LIVE!! (normal conditions, assumed numbers): stopping is easy, catching is hard

I started with a loose condition: the trains simply catch the aircraft through friction.

- The aircraft cannot touch down slower than its stall speed (nominal 188 km/h), so it comes in at 217 km/h. The trains run at 80 km/h. **The speed difference is 137 km/h.**
- The trains hold 80 km/h until the speeds match (S1), then every car applies regenerative braking.

![D-LIVE!! normal conditions](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai11_dlive_en.png)

| Quantity | Median (16–84%, 200 draws) |
|---|---|
| Stopping distance | **540 m** (450–633). Within 1 km in 100% of draws |
| Who does the stopping | Train regenerative braking 90%, thrust reversers 10% |
| **Catch slide** (how far the aircraft slides relative to the trains) | **161 m** (113–209) |

Stopping within 1 km is easy. But before the speeds match, the aircraft slides 161 m relative to the trains and **runs off the front of a 93.6 m train** (the track is elevated, so once the centre of mass passes the front, it falls).

- If the trains brake immediately (S2), the stopping distance shrinks to 450 m, but **the slide grows to 180 m**. Trying to stop early makes the catch harder. **Match speeds first, then stop** is the right order.
- The gap between the trains works as a **guide that stops rotation**. A 20% left–right friction difference alone would turn the aircraft 26° during the catch without a guide. The sideways force on the guide is only **2% of the aircraft's weight**. As with the knee ligament last time, **stopping with structure is cheaper than stopping with control**.

### 3. D-LIVE!! (every in-story condition, assumed numbers): suddenly hard

Then I noticed I had left out the story's **"a wing touches anything and it explodes"**. So I added it.

- The gap between the trains is about 1 m (assumed track spacing of 4.0 m minus the car width), narrower than the 2.69 m fuselage. So the fuselage **rests on the inner roof edges of both trains**.
- The CRJ200 has low-mounted wings. The wings pass **just above the roofs**, and the roofs carry air-conditioning units and similar equipment (assumed 0.25 m).

![Every in-story condition](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai11_dlive_story_en.png)

| Flaps | Touchdown speed | Gap between wing and roof equipment | Catch slide |
|---|---|---|---|
| 45° (normal landing) | 217 km/h | **−50 cm (contact, explosion)** | 161 m |
| 20° | 235 km/h | −24 cm | 207 m |
| 0° (up) | 273 km/h | −0.5 cm (+1 cm with no bank) | 316 m |

- Lowered flaps stick out below the wing, so in a normal landing configuration they hit the roof equipment. **The only way to clear the wings is to raise the flaps, which means landing faster, which doubles the slide.** The constraints pull against each other.
- The gap is a few centimetres, and **the aircraft may bank only about 1°** (0.55–1.73°).
- With 6-car trains, **0 of 200 draws** met every condition.

In the story the trains were (as I remember it) coupled to a lot of cars, so I also increased the train length.

| Cars per train | Train length | Draws meeting every condition |
|---|---|---|
| 6 | 93.6 m | 0% |
| 12 | 184.8 m | 5.5% |
| 18 | 276.0 m | 30% |
| 24 | 367.2 m | 47% |

What helps is **length, not mass** (the distance available to catch). The stopping distance barely changes as cars are added. And no matter how long the trains, success is capped by whether the wings clear at all (56%).

The story's condition of "one shot, no take two, no practice and no simulation" means deciding everything once without knowing the friction or the roof equipment height. The Monte Carlo percentage can be read as the chance of success under that condition. **Not impossible, but it needs a feat of skill**, exactly as the story says. (These are still assumed numbers; with the story's actual numbers the difficulty moves elsewhere, as section 4 shows.)

### 4. D-LIVE!! (redone with the story's actual numbers)

These are the conditions I checked in volume 10 (Kindle edition).

| In the story | In the model |
|---|---|
| Two 6-car sets (12 cars, 2000 series), safety limiter off, both running side by side at 100 km/h | 2 × 6 cars, 93.6 m each, trains at 100 km/h |
| Final relative speed 50 km/h, landing speed 150 km/h | Touchdown at 150 km/h ground speed (a 50 km/h difference) |
| Headwind 8 m/s | Airspeed 179 km/h |
| 1700 m out, 10° approach angle | 300 m altitude, 41 s to touchdown, sink rate 7.35 m/s |
| 1 km straight, every car using regenerative braking "and so on", reversers at the end | Trains brake at the deceleration limit; reversers only after speeds match |

My assumptions in sections 2 and 3 had a speed difference of 137 km/h or more. The story has **50 km/h**, and that changes the picture completely.

![The story's actual numbers](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai11_dlive_canon_en.png)

![Top view of the airliner sliding between two trains and stopping](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art07_dlive.gif)
*The computed motion from above (3x speed, nominal values). Grey lines mark every 10 m of ground. The touchdown point (20 m from the rear of the trains) was picked just for the drawing.*

| Quantity | Nominal | Monte Carlo, 200 draws |
|---|---|---|
| Catch slide | **32 m** (speeds match after 4.6 s) | 28 m (22–37). Fits between the trains in **100%** |
| Touchdown to stop | **447 m** (25 s) | 446 m (414–494). Within 1 km in **100%** |
| Stall speed (full flaps) | **188 km/h** (faster than the 179 km/h airspeed) | Available load factor 0.93 (0.84–1.04) |
| Can flare out of the 10° approach | Only if the aircraft weighs about 16.8 t or less (empty weight 13.8 t) | **14%** |
| Everything (wing clearance included) | — | 0.5% (1 draw) |

- **With the story's numbers, catching and stopping are comfortable.** "Slide it and stop it" works as drawn.
- The difficulty moves to **flying**. An airspeed of 179 km/h is just below the CRJ200's full-flap stall speed. It flies only if the aircraft is light, with almost no fuel or passengers. **Without the 8 m/s headwind the airspeed would be 150 km/h, and it could not fly at all.** That wind is the speed margin.
- Sweeping the relative speed: too slow and it stalls, too fast and it slides too far. The window where both work is **60–70 km/h** (40% if the wings are assumed to clear). The story's 50 km/h **keeps a safe margin for the catch and pushes the flying side to the edge.** For a one-shot attempt where a missed catch is fatal, that is a sensible choice.
- About the wing and flap clearance over the roofs (section 3): the dialogue never mentions flaps, but **the artwork shows the flaps lowered while the aircraft is being stopped**. Minagawa draws this kind of detail carefully, so I take the artwork as correct and read it as "the wings clear" (the roof geometry in section 3 was my assumption). Then the chance of success with the story's numbers is **14%** at 50 km/h, and the only remaining difficulty is **flaring a light aircraft out of a 10° approach at the edge of stall**.

#### Flap angle, and a misjudged braking force

The story never states the flap angle, so I swept it together with the relative speed (assuming streetlights and poles stand outside the wingtips; the wingtips overhang the outer edge of the trains by about 7 m, and a pole there would break the scene from the start).

![Flap angle and braking force](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai11_dlive_post5_en.png)

- The best combination is **full flaps (45°) at about 65 km/h relative, with roughly 40% success**. At 30° it is 28%, at 20° it is 12%. Shallower flaps raise the stall speed, so the aircraft must arrive faster and the catch gets harder.
- The story hints that the masses may have been misjudged, and ends with the reversers. The aircraft (about 19 t) is only 6% of the two trains (about 300 t), so **misjudging the aircraft's mass changes the stopping distance by only 0.5%**. Mass matters for whether it can fly, not for stopping.
- On the other hand, **if the trains' braking force falls below 0.36 of what was expected, they cannot stop within 1 km without the reversers** (with reversers they hold out to 0.29). Sweeping the braking force between 0.3 and 1.0 of the estimate, the reversers save 8.5% of cases. "Something unexpected happened, and the reversers finished the job" is a physically sound piece of staging.

## Where we are: three things you can do against inertia

Putting this round's three scenes together with the earlier work on stopping gives this picture.

| Action | What changes | What it needs |
|---|---|---|
| **Change the heading** | Only the body's orientation | Internal motion (AMBAC, wheels, arms) or a small external force |
| **Change the velocity direction** | The path of the centre of mass | A large external force (ground, another body, air) |
| **Stop** | Kinetic energy and momentum | External force × time (distance), and somewhere to dump it |

- AMBAC can only do the first. "Landing facing the exit but drifting outward" in the lifting turn is exactly this distinction.
- In every scene the expensive part is **stopping**. To stop, first get into a state where braking force exists (a contact that is not sliding), and **match speed and attitude before you stop**.
- Hints for structural design and mechanisms:
  - Stopping rotation is cheaper with **structure (guides, stoppers)**.
  - Build in a stopping element from the start.
  - Braking can be limited by **power** (regenerative braking hit its power limit in every case).
  - **Length** (stopping distance) matters more than mass.
  - The first thing to run out is the **attitude margin**: a few centimetres of clearance, about 1° of bank, and the margin to match speeds before contact without stalling (load factor 0.93 with the story's numbers).

### What did not work (selection)

- **F129**: I wrote the gyroscopic-roll hypothesis after seeing the result in the computation check. It is marked as not pre-registered. From now on the check uses only cases different from the result.
- **F131**: The first run said the lifting turn was 0.27 s faster in the hairpin. In fact a ground line that never left the ground was faster; **the optimisation of the comparison (the ideal line) was too weak**. When a new trick looks faster, suspect the optimisation of the baseline first.
- **F133**: The prediction that the lifting turn is faster in a hairpin failed.
- **F135**: The first *D-LIVE!!* run left out "a wing touches anything and it explodes". Adding it made the scene infeasible with 6-car trains (section 30-3 of the doc).
- **F137**: The Monte Carlo with every in-story condition was too heavy and hit the 30-minute limit. Quantities not needed for judging are now computed only for the best case.
- **F139, F141**: Among the hypotheses for the story's numbers, the "approach L/D" one judged a value that only exists if the aircraft can fly (the result was nearly balanced anyway). The "wings do not clear" one was almost fixed by my assumed wing-root and flap geometry, so it only confirmed the assumption.

### About the errors

- **Statistical**: 200 Monte Carlo draws (60 for section times).
- **Computational**: halving the step changes results by 0.01° or less and 0.02 m or less; agreement with hand formulas is within 0.03%. The section-time optimisation moves ±0.05 s with the starting points.
- **Systematic**: fan size and lever arm (power ratio 1.2–3.6), wheel and body inertia (roll 34–81°), aircraft mass (slide 114–199 m; with the story's numbers it decides whether the aircraft can fly), headwind (load factor 0.86 / 0.93 / 1.005 at 6 / 8 / 10 m/s), roof equipment, wing-root height and track spacing (clearance ±20 cm). None of these are published; all are assumptions.

## Next

- **"Natural braking" for a tank-type vehicle.** This round gives three questions: where to brake (start from the **power limit** of the drive unit), in what order (**without the tracks slipping**), and where the reaction goes (nose-down pitch of the hull, sway of whatever sits on top, a turret or an upper body).
- After that, **back to the humanoid joints**, to decide which body parts take on stopping, catching and anti-rotation roles.
- For the lifting turn, I would like to measure its benefit as **overtaking when the rival blocks the ideal line**, as a question of line choice.

As a fan, I am very happy to be able to say, with real-world physics, that the fictional feat is "not impossible". Next, a tank, to look for the best way to stop.

## References and sources

- *Future GPX Cyber Formula* official site, SAGA TEAM (ν-Asurada AKF-0 specs): https://www.cyber-formula.net/saga/team/
- Ryoji Minagawa, *D-LIVE!!* vol. 10 (Shogakukan), episode 31. The story's numbers (two 6-car sets, 100 km/h, 50 km/h relative, 8 m/s headwind, 1700 m, 10°, 1 km) were checked in volume 10. The first summary came from a reader's blog (https://ameblo.jp/yoshiki-0722/entry-10743573894.html).
- Bombardier CRJ100/200 (Wikipedia specs): https://en.wikipedia.org/wiki/Bombardier_CRJ100/200
- Aircraft Commerce No. 66, CRJ family specifications (2009).
- Tokyo Monorail 10000 series (Wikipedia specs): https://en.wikipedia.org/wiki/Tokyo_Monorail_10000_series
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`sims/bangai11_fiction.py`, `sims/bangai11_dlive.py`, `docs/30_fiction_inertia.md`)
