---
title: "The \"3×\" of Trans-Am and V-MAX on Humanoid Joints: On the Ground, Gravity and the Floor Give Out First; In Space, Stopping"
tags: [robotics, simulation, python, physics]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F273, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> A side story in the AMBAC series ([entry article](DEVTO_URL_01)). In the "beyond the limits" article I found that a joint's margin is almost entirely {% katex inline %}\theta_m = \omega t_d + I\omega^2/(2\tau){% endkatex %} (**delay part + braking part**), and that most of it is delay ([article 08](DEVTO_URL_08)). This time I use that formula and the same body to ask what the **"performance boosts" of fiction** (Trans-Am from *Mobile Suit Gundam 00* and V-MAX from *Blue Comet SPT Layzner*) would demand of humanoid joints. Predictions were fixed before running; the wrong ones and every build mistake are included. All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Introduction: how many times is "3× performance" for a joint?

After the "beyond the limits" round the thought was: "it can take more abuse than I expected, so let's reproduce fiction's abuse next." Two subjects:

- **Trans-Am** (*Gundam 00*): releasing stored particles all at once for a short burst of **three times normal performance**; afterwards performance drops sharply.
- **V-MAX** (*Layzner*): removing the machine's limits for a short burst of high mobility, an example of a **pure speed boost**.

Both are shown as "strain on the machine", but the stories never put numbers on where the frame or joints take it. I am not judging the settings; I use them to ask **where a faster, stronger humanoid body hits its limit first**.

Conclusions first:

1. **What "3×" means changes everything.** 3× speed needs 9× torque and 27× power.
2. **On the ground (Trans-Am), gravity and the floor give out before the joints.** You cannot squat faster than free fall, and fast landings slip.
3. **In space (V-MAX), as long as the motion goes to plan, the joints are hardly strained.** The strain appears **when it has to stop unexpectedly**.
4. **The load goes to the pilot, not the frame.** Limb motion alone puts 10–60 g on the cockpit.
5. I tripped six times while building (F163–F168), four of them on **feedback with delay**.

## What I did (common to both)

### Three readings of "3×"

For an inertia-dominated motion (accelerate through an angle at full effort and stop), the torque needed is {% katex inline %}\tau \propto I\omega^2/\theta{% endkatex %} and the power {% katex inline %}P \propto \tau\omega \propto \omega^3{% endkatex %}. So "3×" can mean three things:

| Reading | Torque | Speed | Power |
|---|---|---|---|
| τ3: 3× force | × 3 | × √3 = 1.73 | × 5.2 |
| P3: 3× power | × 2.08 | × 1.44 | × 3 |
| v3: 3× speed (the afterimages on screen) | **× 9** | × 3 | **× 27** |

If it is "3× speed", fast enough for afterimages, it needs 9× torque and 27× power. If the setting means "3× power", speed only goes up 1.44×.

### Reading it off the margin formula first

From the "beyond the limits" article, the angle a joint travels before stopping (the margin) is

{% katex %}
\theta_m = \underbrace{\omega\, t_d}_{\text{delay part}} + \underbrace{\frac{I\omega^2}{2\tau}}_{\text{braking part}}
{% endkatex %}

If force grows with the square of speed (τ ∝ ω²), **the braking part stays the same and only the delay part grows with speed**. With a 50 ms delay (pilot and sensors), the margins for a human-sized body become (degrees, delay part + braking part = total):

| Motion | Normal | τ3 (speed × 1.73) | P3 (× 1.44) | v3 (× 3) |
|---|---|---|---|---|
| Landing knee | 26 + 5 = 31 | 45 + 5 = 50 | 38 + 5 = 42 | **78 + 5 = 83** |
| Landing hip | 14 + 10 = 24 | 25 + 10 = 35 | 21 + 10 = 31 | 43 + 10 = 53 |
| Shoulder + weapon | 20 + 14 = 33 | 34 + 14 = 48 | 29 + 14 = 42 | 60 + 14 = 73 |
| Wrist + weapon | 13 + 7 = 20 | 23 + 7 = 30 | 19 + 7 = 26 | 40 + 7 = 47 |

At v3, more than half the knee's range (140°) is taken up as "room to stop". **If reactions are also 3× faster (delay 50 → 17 ms), the margins are back to normal.** To make "3×" work, not only the machine but **the pilot (and the controller) must react 3× faster**.

### In a giant body, the kind of limit swaps

Exia (fan sources: 18.3 m tall, 57.2 t; not yet checked against official material) is s = 10.8× the human-sized body (1.70 m). Doing the same motion under gravity-similarity (time ∝ √s):

- With the same 50 ms delay, **the delay part becomes 1/√s = 0.30×** (giant bodies move slowly, so delay matters less): landing knee 26° → 8°.
- With the same material strength (torque ∝ s³), **the braking part becomes 5.1×**: landing knee 5° → 24°, shoulder + weapon 14° → 69°.

At human size delay sets the limit; **for a giant humanoid, braking force does**. The order flips.

## Trans-Am: "3×" on the ground with the whole body

### Predictions written beforehand

The body from the "beyond the limits" round (97 kg; range, ligament, soft-tissue contact and floor unchanged), with **servo torque limit and stiffness (kp) multiplied by tk** to make motions faster. 16 individuals × 2 timesteps (0.5, 0.25 ms). Predictions committed with the script before running.

| Name | tk | Fast squat descent time T_d [s] | Two-foot landing height h [m] |
|---|---|---|---|
| Normal | 1 | 0.6 | 0.2 |
| τ3 | 3 | 0.346 (= 0.6/√3), 0.2 | 0.6 (√3× fall speed), 1.8 |
| v3 | 9 | 0.2 (= 0.6/3), 0.15 | 1.8 (3× fall speed) |
| After (cool-down) | 0.5 | 0.6, 1.0 | 0.2, 0.05 |

- **T2a** (similarity): τ3 at 0.346 s and v3 at 0.2 s succeed as often as normal at 0.6 s (≥ 0.8)
- **T2b**: 3× force does not make it 3× faster (τ3 at 0.2 s fails)
- **T2c** (landing): τ3 at 0.6 m and v3 at 1.8 m ≥ 0.8; τ3 at 1.8 m < 0.3
- **T3** (cockpit G): v3 squat 8–16 g, v3 landing ≥ 36 g
- **T4** (structure): with enough force, ligaments and range ends are hardly used
- **T5** (cool-down): at 0.5× torque, normal squats and landings succeed < 0.5

### Result 1: run as pre-registered, almost everything failed

| Name | Motion | Success [95 %] | Trunk G |
|---|---|---|---|
| Normal (tk 1) | squat 0.6 s / land 0.2 m | 1.00 / 1.00 | 2.1 / 11.9 |
| τ3 (tk 3) | squat 0.346 / 0.2 s | 0.19 [0.03, 0.38] / 0 | 6.0 / 7.7 |
| τ3 | land 0.6 / 1.8 m | 0.38 [0.25, 0.50] / 0 | 29.1 / 33.7 |
| v3 (tk 9) | squat 0.2 / 0.15 s | 0 / 0 | 18.3 / 18.0 |
| v3 | land 1.8 m | 0 | 62.5 |
| After (tk 0.5) | squat 0.6 / 1.0 s | 0 / 0.12 | 2.0 / 2.3 |
| After | land 0.05 / 0.2 m | 1.00 / 0.12 | 5.8 / 8.0 |

"Under similarity it succeeds as often as normal" was almost wiped out. I separated the causes with 4 individuals at a time.

**Cause 1 (F163): multiplying stiffness kp by 9 as well.** With kp × 9, **4 of 4 fell even at normal speed (0.6 s)**. At a 0.1 ms step, 1 of 2 stayed up, so part of it is numerical stiffness (too stiff for MuJoCo's step). With kp left normal and only the torque limit × 9, all 4 succeeded at 0.6 s.

Force limit (how hard you can push) and position stiffness (control bandwidth) are different things. Expressing "3× performance" as 3× of both was a modelling mistake. **Raise both together and the control and contacts give out first.**

### Result 2: with kp back to normal, "3× force lands from 3× height" held

![The mock landing with 3x and 9x torque](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art10_transam.gif)
*The mock in motion (1/3 speed, kp back to normal, one of the 16 bodies). Left to right: normal from 0.2 m, 3× torque from 0.6 m, 9× torque from 1.8 m.*

| Name | Motion | Success [95 %] | Trunk G | Knee speed [rad/s] |
|---|---|---|---|---|
| Normal | squat 0.6 s / land 0.2 m | 1.00 / 1.00 | 2.1 / 11.9 | 2.0 / 9.3 |
| τ3 | squat 0.346 / 0.2 s | 0 / 0 | 5.9 / 7.2 | 3.5 / 4.7 |
| τ3 | **land 0.6 m** / 1.8 m | **0.91 [0.75, 1.00]** / 0 | **28.7** / 33.1 | 13.8 / 26.9 |
| v3 | squat 0.2 / 0.15 s | 0 / 0 | 15.8 / 16.6 | 4.7 / 5.6 |
| v3 | land 1.8 m | 0 | **63.8** | 16.1 |
| After | squat 0.6 / 1.0 s | 0 / 0.12 | 2.1 / 2.4 | – |
| After | land 0.05 / 0.2 m | 1.00 / 0.12 | 6.0 / 8.2 | – |

(This table comes from conditions fixed after the run, so it is not used to judge the predictions.)

- **With 3× force it can land from 3× the height** (√3× fall speed): 0.91 at 0.6 m, where normal force gives 0. Trunk G goes from 12 to 29 g.
- v3 at 1.8 m (3× fall speed) fails every time even with 9× force: **the feet slide 4–37 cm**. Floor friction does not triple.
- Range ends and ligaments are hardly used in any case. With a stronger machine, **the load goes to the servos, the cockpit (G) and the floor (slip), not to the frame's stoppers** (T4 holds).

### Result 3: why every squat failed: the gravity wall

Even with kp fixed, every fast squat fell. Computing the plan itself (bottom at 0.55 m, CoM drops 0.245 m) and its peak downward CoM acceleration made the reason clear:

| Descent time T_d [s] | 1.0 | 0.6 | 0.4 | 0.346 | 0.3 | 0.25 | 0.2 | 0.15 |
|---|---|---|---|---|---|---|---|---|
| Planned downward CoM acceleration [g] | 0.14 | 0.40 | 0.89 | **1.19** | 1.58 | 2.25 | 3.48 | 6.03 |
| Success in the "beyond the limits" round (normal force) | 1.00 | 1.00 | 0.78 | – | 0 | 0 | 0 | 0 |

**A plan above 1 g is a plan to go down faster than free fall.** Legs can only push on the floor, not pull, so no amount of force lets legs alone do it.

![Trans-Am summary](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai13_transam.png)
*(a) Margin per reading of "3×" (solid: delay part, light: braking part). (b) Whole-body success (blue: pre-registered, kp also × tk; orange: post hoc with kp normal. The legend's "F149" is the number before renumbering; it is F163 in this article). (c) Cockpit G (dashed: ~9 g, sustained limit with a g-suit). (d) Planned downward acceleration (green) and success at normal force (orange): success drops where the plan passes 1 g*

This also **corrected one reading from the "beyond the limits" round (F164)**. There I read the fast-squat failures as "cannot brake at the bottom". But the boundary (0.36–0.37 s) sits exactly where the planned acceleration passes 1 g (0.89 g at 0.4 s, 1.19 g at 0.346 s). The correct reading: **it tried to go down faster than gravity, the feet left the floor, it fell late and only then braked.** I had not checked "does the plan exceed gravity?" when writing the prediction.

### Verdicts

| Prediction | Result | Verdict |
|---|---|---|
| T2a similar success under similarity | 0–0.19 as pre-registered; squats 0 even after the kp fix (gravity wall) | **Fail** (F163, F164) |
| T2b 3× force is not 3× faster | τ3 at 0.2 s is 0 (but because of gravity); v3 at 0.15 s ≥ 0.5 also failed | **Half** |
| T2c landing | 0.38 / 0 as pre-registered; with kp normal τ3 0.6 m is 0.91, v3 1.8 m is 0 (slip) | **Fail** (only τ3 holds post hoc) |
| T3 cockpit G | squats 15.8–18.3 g (a bit above), landing 62.5–63.8 g | **Mostly holds** |
| T4 enough force → no ligament/end use | ligament 0–68 N·m (68 only for v3 0.15 s), ends 0 | **Holds** |
| T5 cool-down < 0.5 | squats 0 / 0.12, 0.2 m landing 0.12; **only the 5 cm landing is 1.00** | **Mostly holds** |

### Reading Trans-Am

- **To move at "3×" on the ground you need thrusters that press the body down and pull it down.** A 0.2 s squat at v3 (3.5 g downward) is impossible with legs. If Exia's GN verniers can fire downward, it works; that is my answer to the on-screen motion (speculation).
- That Trans-Am is mostly shown in space or mid-air can be read as **gravity and friction being the first limits on the ground** (speculation).
- **The limit reaches the pilot before the frame.** Trunk G of 29–64 g is far above the ~9 g a person can sustain.
- **After it ends, standing is barely possible.** At half force, neither a deep squat nor a 0.2 m landing works (a deep squat needs 125 N·m at the knee just to hold still). The "sharp performance drop" becomes "time unable to move" for a humanoid.
- The margin table says mastering Trans-Am needs **faster reactions too**, which fits the story's pilot with fast reactions awakening as an Innovator (speculation).

The reaction to all this was: "looks like the conclusion is going to be 'don't use Trans-Am'." So what about space, with no gravity and no floor? That is V-MAX.

## V-MAX: a "pure speed boost" in space

### Setting and model

- Layzner (Japanese Wikipedia specs): 9,520 mm tall, 13,750 kg. I found no numbers for V-MAX's speed factor, duration or pilot G, so **the factor k is varied over {1, 2, 3, 5}**.
- The same 97 kg body, **gravity set to zero, floating 3 m above the floor**.
- Motion: the basic AMBAC pitch move, the **tuck**: hip 0 → 90°, knee 0 → 110°, shoulder 0 → 60° (each 30° short of its range end). Minimum jerk over T = 0.6 s / k, hold 0.4 s, return over T. The change in trunk pitch is the AMBAC effect itself.
- Control: **computed torque** for the floating body (inverse dynamics including the trunk's reaction) as feedforward, plus delayed feedback:

{% katex %}
\tau = \mathrm{clip}\Big(\tau_{ff} + M_r\big(\omega_n^2 e + 2\omega_n \dot e\big),\ \pm\tau_{max}\Big),\quad e = q_{ref}(t-t_d) - q(t-t_d)
{% endkatex %}

- Two readings of the boost: **strong** (torque limit × k², exactly the force needed to do the same motion k× faster) and **fixed** (normal torque, only the speed command × k).
- **Unplanned stop**: mid-tuck, at T/2 when the hip is fastest, a "stop" is issued. It reaches the joints after t_d; until then the plan continues. Three ways to stop:
  - **estop**: when it arrives, freeze the command at the angle where the stop was issued; only feedback stops the joint
  - **ebrake**: from the planned state at arrival, build a constant-deceleration path with {% katex inline %}a_b = 0.5\tau_{max}/I_j{% endkatex %} and track it (**planned braking**)
  - **ebrakeF**: like ebrake, but with normal torque

8 individuals (trunk mass ±10 %) × 4 k × 3 delays (0, 20, 50 ms) × 2 timesteps (0.2, 0.1 ms) × 5 modes = 960 runs.

### Three stumbles while building (F165–F167)

Test runs with one individual to build the controller failed three times:

1. **F165: 10 Hz feedback with a 50 ms delay diverged.** PD with delay oscillates when {% katex inline %}\omega_n t_d{% endkatex %} is large. → bandwidth lowered to {% katex inline %}\omega_n = \min(2\pi\cdot 10,\ 0.25/t_d){% endkatex %}.
2. **F166: comparing the delayed measurement with the *current* command.** Even when tracking perfectly, speed × t_d shows up as error and it overpushes (k = 1, 50 ms: knee overshoots 25°; 0° at zero delay). → compare with the command at the same time; overshoot dropped below 0.2°. Before that, computing feedforward from the floor-fixed body's diagonal inertia {% katex inline %}M_{ii}{% endkatex %} also overshot badly because it ignored the trunk's reaction; I switched to computed torque for the floating body.
3. **F167: bang-bang braking ("push back at max torque until the measured speed crosses zero") went wild in reverse.** The floating body's effective inertia is small (hip 1.8 kg·m², knee 0.4 kg·m²), so max torque stops it in a few ms, but the measurement is 50 ms late, so it keeps accelerating backwards (k = 1, 50 ms: hip 6° past its range end, end force 2,010 N·m, ligament 2,384 N·m, 15 g). → switched to planned braking (ebrake).

Test runs used only delays of 0 and 50 ms, and the predictions were written after seeing those numbers (all of them are recorded in the docs).

### Predictions written beforehand

- **H1**: strong tuck changes trunk pitch by the same amount (±1°) for every k and delay (AMBAC does not depend on speed)
- **H2**: strong overshoot < 1° for every k and delay (planned motion is robust to delay)
- **H3**: strong cockpit G ∝ k² (±15 %)
- **H4**: fixed: no saturation for k ≤ 3; at k = 5 saturates and overshoots > 2°
- **H5**: ebrake overshoot within ±25 % of θ_m = (angle the plan advances during the delay) + v_a²/(2a_b)
- **H6**: at 20 and 50 ms, estop (feedback only) overshoots more than ebrake
- **H7**: ebrake G grows as k² (G(5)/G(1) ≥ 15) and exceeds 9 g at k = 5
- **H8**: in zero g, no mode passes a range end
- **H9**: ebrakeF (stopping without enough force) passes the hip's range end at k = 3, zero delay
- Difference between 0.2 / 0.1 ms steps < 1°

### Result 1: at 20 ms delay, the planned motion went wild (F168)

In the main 960 runs (413 s), **at 20 ms delay the strong mode (planned motion) went wild**: at k = 3 and 5, overshoot 48–65°, 63° past the range end, end force 6,164 N·m, 27–32° difference between timesteps. Even at k = 1: 6 % saturation, 5.4 g (0.22 g at 0 and 50 ms). Nothing happened at 0 or 50 ms.

Sweeping the delay over 5–50 ms on the spot showed **the hip feedback oscillating while saturated for every delay from 5 to 30 ms** (k = 1, 5 ms delay: 26 % saturation).

The cause: {% katex inline %}\omega_n = 0.25/t_d{% endkatex %} is a stable rule of thumb for a *single* joint. But setting the gain from the diagonal {% katex inline %}I_j{% endkatex %} alone **raises the bandwidth of the coupled hip–knee mode (the smaller eigenvalue of the effective inertia matrix), which the delay destabilises**. At 50 ms the bandwidth is only 0.8 Hz, so it happened not to show. **The real failure was test-running only at 0 and 50 ms.**

Pre-registered verdicts:

| Prediction | Result | Verdict |
|---|---|---|
| H1 AMBAC independent of speed | pitch change 30.0°, max deviation 0.07° | ✓ |
| H2 planned overshoot < 1° | 64.7° at 20 ms, k = 5 (F168) | ✗ |
| H3 G ∝ k² | G(k)/G(1)/k² = 1.00 / 1.00 / 0.99 / 0.97 | ✓ |
| H4 under-powered V-MAX | no saturation for k ≤ 3; at k = 5, 3.1 % saturation, 3.5° overshoot | ✓ |
| H5 planned braking follows the formula | 11 of 12 within ±1.3 %; one +23 % (F168 oscillation) | ✓ |
| H6 feedback-only stop overshoots more | 7 of 8 (k = 1, 20 ms reversed; ebrake oscillated, F168) | ✗ |
| H7 braking G ∝ k², > 9 g at k = 5 | 1.14 → 10.8 g; above 9 g but ratio 9.4 (< 15) | ✗ |
| H8 no range-end hits in zero g | strong 63° past (F168); others did not | ✗ |
| H9 stopping without force hits the end | k = 3, zero delay: hip 2.7° past (end force 719 N·m); 9.0° at k = 5 | ✓ |
| Timestep difference < 1° | 32° (F168 oscillation) | ✗ |

### Result 2: gain from the effective inertia matrix (post hoc)

![The mock tucking in zero gravity](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art10_vmax.gif)
*The mock in motion (1/4 speed, zero gravity, 50 ms delay, with the control fixed afterwards). Left to right: normal speed, 3× speed, and 3× speed with an unplanned stop order midway.*

I changed the feedback gain to multiply by **the floating body's full effective inertia matrix {% katex inline %}M_r{% endkatex %} (a Schur complement)** instead of the diagonal {% katex inline %}I_j{% endkatex %}, computed every step, so every coupled mode gets the same bandwidth. Same 960 runs again (496 s). **These are post-hoc results and are not used to judge the predictions.**

| Prediction | Post-hoc result |
|---|---|
| H2 | max overshoot 0.04° |
| H5 | all 12 within ±1.1 % of the formula |
| H6 | all 8: estop overshoots more (1.2–2.2× ebrake) |
| H7 | 1.14 → 10.7 g, ratio 9.4 (still ✗) |
| H8 | strong, fixed, ebrake stay 13–30° short of the end; **estop passed it in one case by 0.28°** (k = 3, 50 ms, knee ligament 203 N·m) |
| Timestep difference | max 1.33° (ebrake k = 3, 50 ms), otherwise ≤ 0.5° |

Numbers (delay 0 / 20 / 50 ms, mean of 8):

| | k = 1 | k = 2 | k = 3 | k = 5 |
|---|---|---|---|---|
| strong G | 0.22 | 0.87 | 1.95 | 5.32 |
| ebrake overshoot (hip) | 9.9 / 15.3 / 22.6° | 9.9 / 20.3 / 34.2° | 9.9 / 24.8 / 45.4° | 9.7 / 33.8 / 54.3° |
| estop overshoot (worst joint) | 2.0 / 19.5 / 46.9° | 4.0 / 38.1 / 69.7° | 5.9 / 55.2 / 75.2° | 9.9 / 73.0 / 65.8° |
| ebrakeF overshoot | 9.9 / 15.3 / 22.6° | 39.6 / 47.9 / 50.8° | 77.6 / 77.8 / 63.9° | 83.7 / 81.5 / 63.1° |
| ebrake G (zero delay) | 1.14 | 3.18 | 5.44 | 10.75 |

![V-MAX summary](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai14_vmax.png)
*(a) Travel past the stop angle in an unplanned stop (dotted: θ_m formula; dashed: ~75° to the hip's range end). (b) Trunk pitch change per tuck (50 ms delay). (c) Cockpit G from limb motion alone (dotted: k²; dashed: ~9 g)*

### Reading V-MAX

1. **AMBAC does not grow with speed.** One tuck turns the trunk 30.0°, and still 30.0° at k = 5. The attitude change is set by limb shape (how far you bend); speed only gets there sooner. **V-MAX turns fast because it covers the same angle in less time.**
2. **In zero g there is surprising torque to spare.** Normal torque does not saturate up to k = 3. On the ground, Trans-Am saturated first on holding up its weight.
3. **Planned motion is robust to delay.** The feedforward does almost all the work; feedback only makes small corrections. Overshoot 0.04° even at 50 ms.
4. **The limit shows up in the unplanned stop.** Overshoot followed the "beyond the limits" formula (±1 %):
   - the braking part v²/(2a_b) is **independent of k** if torque scales as k² (9.9°)
   - the delay part **grows in proportion to k** (12.7 → 44.6° at 50 ms)
   - **stopping with feedback alone overshoots 1.2–2.2× more than planned braking.** With delay you have to lower the bandwidth, so feedback cannot brake. In a body with delay, **the way to stop must also be planned in advance**.
5. **Speed it up without the force and it cannot stop.** In ebrakeF the braking part grows as k², and at k = 3 the hip hits its range end (627–719 N·m). **A speed boost must boost braking force too, or the stopper does the stopping.**
6. **The load comes back to the pilot.** Even a planned tuck scales G as k² (5.3 g at k = 5); an unplanned stop gives 10.7–10.8 g, above the ~9 g sustained limit from limb motion alone. Thruster G comes on top.
   - H7's ratio stayed at 9.4 because the k = 1 G (1.14 g) is lifted by the acceleration step at the start of braking (picked up by the 10 ms difference). From k = 2 to 5: 3.18 → 10.75 g (× 3.4; k² would be × 6.25). Braking acceleration scales as k², but braking time shrinks as 1/k and the 10 ms average rounds it off.
7. **Size**: Layzner (9.52 m) is 5.2× its pilot (treated as 1.82 m). Doing the same angle in a human's time scales cockpit acceleration with length, 5.2× (28 g at k = 5). If V-MAX moved on a human time scale, limb AMBAC alone would endanger the pilot.

## Everything that went wrong

| No. | What | Why | Lesson |
|---|---|---|---|
| F163 | Modelled Trans-Am as "torque limit and stiffness kp × tk"; it fell even at normal speed | Force limit and control bandwidth are different things; too stiff, feet bounce, and at 0.5 ms the numerics are doubtful | Say exactly what "n× performance" multiplies |
| F164 | Read the fast-squat failure in the "beyond the limits" round as a braking limit | The boundary is where the planned downward acceleration passes 1 g | Before predicting, check that the plan does not exceed gravity |
| F165 | 10 Hz feedback with 50 ms delay diverged | Delayed PD oscillates when ω_n t_d is large | Lower bandwidth with delay |
| F166 | Compared delayed measurement with the current command / feedforward from the floor-fixed inertia | v·t_d shows up as error / trunk reaction missing | Compare at the same time; floating body, floating-body inverse dynamics |
| F167 | Bang-bang braking went wild in reverse | Small effective inertia stops in ms, then it accelerates back during the remaining delay | With delay, plan a constant deceleration and track it |
| F168 | Gain from the diagonal inertia, test runs only at 0 and 50 ms | Coupled-mode bandwidth goes up; unstable only for 5–30 ms delays | Gain from the effective inertia matrix. **Test-run every condition the main run will sweep** |

Half of this round's failures (F165–F168) were about **feedback with delay**. Each is textbook material I thought I knew, but it came back in a new form with **a floating body, delay and coupled joints**. Real robots often have 20–50 ms of sensor delay, so I am glad to have stepped on these here.

## About the errors

- **Statistical**: Trans-Am uses a bootstrap over 16 individuals (95 %): τ3 at 0.6 m is 0.91 [0.75, 1.00], cool-down 0.12 [0, 0.31]; others are 0 or 1. V-MAX is the mean of 8 (judged by overshoot angle, not success).
- **Computational**: the kp × 9 Trans-Am form changes with the timestep (1 of 2 stands at 0.1 ms), so part of the pre-registered failure is numerical (F163). With kp normal, no individual changes verdict with the step. V-MAX post hoc: max 1.33° between steps.
- **Systematic**:
  - Specs from fan sources and Wikipedia (not checked against official material). Trans-Am's duration and V-MAX's factor have no published numbers, so I varied them.
  - The reading of "3×" alone changes the landing knee margin from 42° to 83°, almost 2×.
  - Delay 50 → 20 ms takes the v3 landing knee margin from 83° to 36°.
  - The size-scaling assumption (same material strength, or enough strength to move like a human) changes the braking part by 1–5×.
  - In Trans-Am, multiplying kp by tk also multiplies the damping kv by tk, so the damping ratio goes up by √tk (3× at tk 9). That systematic is inside the pre-registered result.

## Where things stand: where a speed boost hits a humanoid's limit

| | Trans-Am (ground) | V-MAX (space) |
|---|---|---|
| First limit | **Gravity** (cannot go down faster than 1 g) and **the floor** (slip) | **Unplanned stop** (delay part grows with k) |
| Joint frame | Hardly used if force is enough | Hardly used for planned motion; hits the end when stopping without enough force |
| Pilot | 29–64 g | 5–11 g from limbs alone (thrusters extra) |
| What it needs | Thrusters to press and pull the body down, fast reactions | A plan for how to stop, braking force × k² too |

"Don't use Trans-Am" because on the ground gravity and the floor break first. "Don't stop in V-MAX", or if you must, plan how. **In both cases the last remaining limit of a speed boost is stopping.** The same conclusion as the "beyond the limits" and hammer-throw rounds, now confirmed from the fiction side too.

For physical AI: **in a body with delay, keep stopping motions pre-planned rather than leaving them to feedback.** Planned braking stops exactly as the formula says (±1 %), so when an unplanned stop arrives, you can compute in advance the margin to the range end from the remaining plan (the angle travelled during the delay) and the braking part.

## Next

- Add downward thrust: can a 3×-speed squat or landing be done, and how many times body weight must the thrust be?
- A fast-reacting pilot (about 20 ms, like human reflexes): v3 margins and V-MAX stops
- Pilot load with thruster G added
- V-MAX with fast arm swings (weapons)
- Checking specs and Trans-Am's duration against official material

Next, with the same tools, the movie and game favourite: the **superhero landing** (one knee and one hand on the ground).

## References and sources

- Works: *Mobile Suit Gundam 00* (Trans-Am, Gundam Exia) and *Blue Comet SPT Layzner* (V-MAX, Layzner). Numbers come from public fan sources and Wikipedia and were not checked against official material. They are used as subjects for calculation, not to judge the settings.
- Sustained G limit (~9 g with a g-suit): used as the common rule of thumb for fighter pilots.
- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," *IROS*, 2012.
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`sims/bangai13_transam.py`, `sims/bangai14_vmax.py`, `docs/33_transam.md`, `docs/34_vmax.md`)
