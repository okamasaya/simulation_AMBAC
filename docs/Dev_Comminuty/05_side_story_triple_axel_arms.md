---
title: "What Makes a Triple Axel with Arms Overhead Hard? A Physics Simulation and My Own AutoML Tool Take It Apart"
tags: [physics, simulation, mujoco, python]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F273, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> A side story in the AMBAC series. In the main series I tested AMBAC, the Gundam idea of turning your body in space by swinging your arms and legs, with nothing but CPU simulations: no real robot and no GPU ([entry article](DEVTO_URL_01)). This time I apply the same equation to **human jumping**. All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

> **Disclaimer.** Everything below uses a **generic athlete model** built from published body-segment proportions and literature values for the triple axel. **It is not an analysis of any specific skater.** Where a real paper is discussed, I only check whether the model is *consistent* with what the paper reports.

## Introduction: thinking about moment of inertia led me to the ice rink

The core AMBAC equation says, roughly, that how far your trunk turns is set by the **ratio of the moments of inertia** of your limbs and trunk. I had spent the whole series applying this to robot limbs. If you think about moment of inertia long enough, though, you notice something.

**The most familiar example of changing your own moment of inertia in mid-air is a figure skating jump.**

In a triple axel (3A), the angular momentum {% katex inline %}L{% endkatex %} is constant once the skater leaves the ice, so the number of turns is

{% katex %}
N=\frac{L}{2\pi}\int_0^{t_\mathrm{air}}\frac{dt}{I(t)}
{% endkatex %}

The arms matter only through {% katex inline %}I(t){% endkatex %}. Pull them in and you spin faster. Everyone knows that part.

A long chat from there brought me to **a paper by Yuzuru Hanyu**. It is a 2021 study, published in the journal *Ningen Kagaku Kenkyu* (Human Sciences Research), on whether wireless inertial-sensor motion capture can be used in figure skating. A skater writing a paper about measuring jumps is the point where my inner fan got very excited.

That led to this question:

> **A triple axel with the arms stretched straight overhead, versus a normal one with the arms folded at the chest. If you compare them in a simulation built for physical-AI work, what is different?**

Intuition says "arms out means larger {% katex inline %}I{% endkatex %}, so slower rotation". But arms pointing **straight up** are *closer* to the spin axis. Is the hard part the rotation, or something else? I started this as a joke question. It ended up back at the most serious conclusion of the robot series: **how you stop things**.

## What I did

Two tools:

- **Physics simulation**: MuJoCo's mass matrix plus conservation laws, integrated with RK4. It is the same setup as the "simulation field" in the main series and runs on a CPU.
- **UC-AutoMaiL**: my own AutoML package (an alpha on PyPI; the runs used 0.4.1a0, and re-running them on 0.4.1a3 gave the same results). Here I used its **simulated annealing to search for the timing of raising the arms**.

The roles are separate, and I want to be upfront about it. **The simulation compares the arm poses, and UC-AutoMaiL optimizes how to raise the arms.** UC-AutoMaiL was used only for that schedule search, not for the later optimizations or Monte Carlo runs.

### Body model

- Segment proportions from de Leva (1996): 1.70 m, 62 kg, plus 1.3 kg of boots.
- 3A angular momentum {% katex inline %}L = 32.8 \pm 2.0{% endkatex %} kg m²/s and air time 0.68–0.76 s (Knoll & Hildebrand 1998).
- Arm joint angles are prescribed as functions of time, and the trunk motion is solved from the conservation laws.

My first attempt drove the arms with MuJoCo position servos, and it **blew up within a few milliseconds** (F63). The upper arm's inertia about its long axis is tiny, so the servo damping was far too strong. I went back to the main series' method: prescribe the shape and solve the conservation laws.

Using de Leva's values as-is with tightly folded arms gave **4.62 turns, far too many** (F64), because the model's tuck is too ideal. I added the same {% katex inline %}\Delta I = 0.256{% endkatex %} kg m² to every pose so that a normal 3A comes out at 3.43 turns (4.9 rev/s × 0.70 s). Where that {% katex inline %}\Delta I{% endkatex %} is placed shows up later as a systematic error.

The quantity I compare is {% katex inline %}K{% endkatex %}: the factor by which {% katex inline %}L\,t_\mathrm{air}{% endkatex %} must change for a given arm pose to reach the same number of turns as a normal 3A. {% katex inline %}K<1{% endkatex %} means the pose spins more easily.

### Result 1: arms overhead actually spin *more* easily

![The mock skater with three arm patterns](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art05_axel_arms.gif)
*The mock in motion (1/10 speed). Same angular momentum and air time; only the arms differ. The red dot marks the face. The body is just sticks and balls.*

![Arm poses and rotation in the 3A](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai03_axel_arms_en.png)

| Arm pose / schedule | {% katex inline %}K{% endkatex %} | Turns | Peak shoulder torque |
|---|---|---|---|
| Folded at the chest (normal 3A) | 1.00 | 3.39 | 223 N·m |
| Hands together overhead (both arms at once) | **0.85** | 3.97 | 426 N·m |
| Overhead, one arm at a time (UC-AutoMaiL) | — | 3.84 | **341 N·m** |
| Opened 20° from vertical (V shape) | 1.26 | — | — |
| Straight out to the sides | 2.15 | — | — |

With the hands together overhead, {% katex inline %}I{% endkatex %} is **16% smaller** than with the arms folded at the chest. "Stretching the arms increases {% katex inline %}I{% endkatex %}" turned out to be true **only for arms out to the side** (F66: a wrong intuition).

The catch is how sensitive this is to angle. Opening just 20° from vertical gives {% katex inline %}K = 1.26{% endkatex %}, which uses up the whole athletic margin in the literature (about 1.25× from the maximum {% katex inline %}L{% endkatex %} and air time). Changing body proportions keeps {% katex inline %}K{% endkatex %} at 0.84–0.87, so **body build is not the deciding factor**.

**Arms overhead are not "harder to spin". What is hard is holding them exactly vertical and having the strength to get them there.** Raising both arms overhead during rotation needed about 1.9× the shoulder torque of a normal tuck.

### Result 2: UC-AutoMaiL found "one arm at a time"

So how should the arms go up? I split the flight into 8 intervals and gave each arm a bit: overhead or at the chest. That makes a **16-bit schedule**, which I searched with UC-AutoMaiL's annealing (`annealing.search_subsets`). The score is the fraction of time spent overhead, minus penalties for missing turns, landing tilt and shoulder torque. One evaluation is one MuJoCo flight.

| Method (250 evaluations × 5 seeds each) | Best score |
|---|---|
| Simulated annealing (UC-AutoMaiL) | **0.81 ± 0.24** |
| Uniform random search | 0.36 ± 0.13 |
| Best hand-made candidate | 0.638 |

Four of the five seeds converged to the same schedule:

> **Raise the left arm first, and the right arm 0.07 s later.**

This cut peak shoulder torque from **426 to 341 N·m (−20%)**. It costs 0.13 turns but is still 0.45 turns more than a normal 3A. The search beat my hand-made schedules ("all overhead", "first half only", "one arm only") after looking at 3.6% of the 16-bit space (2,330 schedules) in about 6 minutes. Seeing my own package earn its keep on a real problem felt good.

(The fifth seed got stuck in a local optimum at 0.387. Annealing is not magic either.)

### Result 3: can muscles alone hold the arms? (blind analysis)

Now the main part. I used shoulder and elbow strength from isokinetic dynamometer studies, plus range of motion, as limits. Then I optimized the arm trajectory (36 variables) to maximize the number of turns. **The hypotheses and decision thresholds were committed to the repo, as documents and scripts, before running anything** (pre-registration), so I couldn't move the goalposts after seeing results.

The best constrained solution reached only **1.99 turns**, nowhere near a 3A at 3.43 (F72). The faster you spin, the harder centrifugal force pulls the arms out, and elbow strength and range of motion run out.

My reading was that **in a real 3A, contact does most of the holding**: pressing the arms against the chest, or clasping the hands. So I redid the study with the same pre-registered protocol, adding trunk contact (push only, friction 0.5) and a hand-clasp force of up to 220 N. This was side story 08, about 5.5 hours of compute.

![Contact and hand clasp](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai08_contact_blind_en.png)

Verdicts:

- Main hypothesis, "with contact, a 3A is reachable (≥ 3.25 turns)": **not supported** (max 2.01 turns).
- "Trunk contact alone barely changes anything": supported (difference 0.02 turns).
- "With hand clasp, an overhead pose appears": **not supported**.

On top of that, the optimizer **never used contact or the clasp at all** (F89). Contact only acts when the arms are near the body, so it never shows up in the gradient around local optima far from there. The limit of local optimization was right there in the results.

So, clearly labeled as **outside the pre-registration**, I checked by how much the muscle limits were exceeded in each phase. This was for **moving** the arms into a fixed pose in 0.2 s, **holding** it, and **opening** again:

| Pose and contact | Move | Hold | Open |
|---|---|---|---|
| Hands clasped overhead, no contact | +198 | +4.7 | +170 |
| Hands clasped overhead, contact + clasp | +198 | **−34.7 (margin)** | +170 |
| Half tuck | −7.4 | −7.4 | +21 |

(N·m. Positive means the limit is exceeded; negative means there is margin.)

**With the hands clasped, *holding* the arms overhead is within literature strength.** But **moving them up or opening them during rotation is 130–200 N·m short**, with or without contact. You can't clasp hands that are still moving, and trunk contact can only push outward, so it can't resist centrifugal force.

The hard part isn't holding. It is **moving the arms while spinning fast**. With literature-level strength, the only way to an overhead 3A is to get the arms up during the slow-spinning takeoff.

### Result 4: checking against the paper, which had no numbers

Then the check against the paper that started all this. It turned out to be a feasibility study of the measurement system, and it reports **no values for moment of inertia, angular velocity, turns, arm angle or body size** (F76: I had planned to "compare numbers" before actually reading it).

So I switched approaches and predicted the model's sensor signals from the hardware specs the study used: gyro ±2000 °/s, accelerometer ±16 g, 60 Hz.

![Comparison with the sensor specs](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai05_sensor_check_en.png)

The trunk's peak angular velocity in a normal 3A is **2005 ± 172 °/s**, right at the gyro's limit. That is consistent with the paper's finding that the 3A rotation was tracked well. The hands and upper arms, though, reach 20–30 g of centripetal acceleration even in the air, beyond the 16 g range.

I also brute-forced **3.3 million combinations** of body size, {% katex inline %}L{% endkatex %}, air time and arm pose (also pre-registered; it took 80 s) to find what is consistent with the finding. The finding mainly constrains air time (about 0.67 s or more), and **it cannot tell overhead arms from folded arms**. My earlier claim that "an overhead 3A would saturate the gyro and lose about half a turn" came from a fixed-{% katex inline %}L{% endkatex %} comparison and was overstated (F79). Telling the poses apart would need the raw data (BVH or gyro time series).

### Result 5: a pitcher's release point

Finally, I ran a Monte Carlo study (200 runs per case, pre-registered) on whether the arms can cancel errors made at takeoff. The idea came from an analogy I like. Japanese pitcher Masumi Kuwata reportedly had the *most* scattered release point under a high-speed camera, perhaps because he was making last-moment corrections that absorbed disturbances. (I also thought of jockey Yutaka Take, whose helmet camera footage is famously steady.)

![Absorbing disturbances at the end](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai07_robust_en.png)

| Arm control (strong disturbance) | Turn error | Success | SD of arm-opening time |
|---|---|---|---|
| Open loop | −0.005 ± 0.236 | 48% | 20 ms |
| Last-moment adjustment | −0.071 ± 0.114 | 66% | 40 ms |
| Adjustment + one-arm tilt correction | −0.038 ± 0.078 | 84% | 40 ms |

Re-choosing when to open the arms at 0.30 s into the flight **doubled the scatter of the opening time (20 → 40 ms) and halved the scatter of the landing turn count (0.236 → 0.114)**. The opening time tracks the takeoff error in {% katex inline %}L{% endkatex %} closely ({% katex inline %}r = -0.89{% endkatex %}). **You let the middle of the motion scatter so that the result comes out the same**, which is exactly the release-point pattern.

It still **missed the pre-registered threshold** of a 20-point gain in success rate by landing at +17.5 points (F83). I did not move the threshold and called the hypothesis "partially supported". The arms can easily remove rotation but cannot add it.

## Where things stand

Putting the five studies together:

> **The difficulty of a triple axel with arms overhead is not *where* the arms go. It is the quality of "stop and hold" control: move them while the spin is still slow, hold them with contact, and fine-tune with the moment you open them.**

This is the same pattern I kept finding with robots in the main series:

- For a ground robot's arm, what disturbed the body was the reaction when **stopping** the arm. Position-servo lag turned that into a hard brake (stages 13–17).
- In the lower-body MPC, servo lag meant the controller **couldn't stop the center of mass in time** (stage 29, F56).

The "sloppy braking" you feel in cheap physical-AI hardware is not a lack of ability to move. It is a lack of ability to **stop and hold**. Coming from human jumping, I arrived at the same conclusion. For hardware, that means three things: (1) design the stopping side (parts, contact, catching) separately; (2) put servo lag into the prediction; (3) do the big motions while loads are low, and leave margin for last-moment correction.

### What didn't work (excerpt)

This series records failures too, and the 3A study alone has **27** of them (F63–F89). A few:

| # | What I tried | What happened / why |
|---|---|---|
| F63 | Drive the arms with position servos | Blew up in milliseconds. Switched to solving the conservation laws |
| F64 | Fold the arms using de Leva's values as-is | 4.62 turns, too many. The tuck is too ideal |
| F76 | Plan to compare against the paper's numbers | The paper had no numbers |
| F79 | Compare arm poses at fixed {% katex inline %}L{% endkatex %} | "Loses half a turn" was overstated. Corrected by brute force |
| F86 | Wrote that the unconstrained optimizer "rediscovered overhead arms without being told" | **The two hands overlapped by 12–22 cm, an impossible solution.** A missing no-overlap constraint. Claim withdrawn |
| F87 | Launched long jobs detached from the environment | The environment restarted after an hour and everything was lost. Now saving checkpoints |
| F89 | Same optimizer with contact added | Contact was never used. A local-optimizer limit |

F86 hurt the most. "The AI rediscovered overhead arms without being told!" was a great headline, but it was a physically impossible solution. **When a result looks too good, look for a missing constraint.**

### About the errors

- **Statistical**: ±0.012 on {% katex inline %}K{% endkatex %} (Monte Carlo over segment values), 1.7–3.5 points on success rates, and ±0.08 turns from optimizer seeds.
- **Numerical**: below {% katex inline %}10^{-7}{% endkatex %} turns from time step and integrator. It does not change any conclusion.
- **Systematic**: the largest is optimizer local optima, so "can't reach a 3A" only means "this method didn't find one". Others: the symmetric model can't cross the arms at the chest as in a real tuck; strength is a constant limit; the placement of the calibration {% katex inline %}\Delta I{% endkatex %}; and body size and {% katex inline %}L{% endkatex %} aren't any real skater's values.

The full numbers and every failure are in the full paper (34 pages, Japanese) and the letter (5 pages, Japanese) in the repository.

## What's next

- **A takeoff model**: generate {% katex inline %}L{% endkatex %} on the ice while raising the arms. This is the real test of "move the arms during takeoff".
- **Global optimization and an asymmetric model**: a search that can reach the region where contact matters (for example CMA-ES), and arms that cross at the chest as in a real tuck.
- **Sensing noise and delay**: the last-moment adjustment assumed perfect state knowledge, so it is an upper bound. Adding sensor noise and delay will show when the decision is best made, which feeds straight into a robot MPC with servo lag. (→ Done in side story 09; see section 4 of ["Robots Are Defined by How They Stop"](DEVTO_URL_06).)
- **Testing against real data**: estimate {% katex inline %}I(t){% endkatex %} and {% katex inline %}L{% endkatex %} from video or IMU data with UC-AutoMaiL's EKF/UKF, and run its consistency diagnostics (`filter_diagnostics`). This study only used the annealing, so the filters come in here.

I started with a joke question and ended up at the main series' most serious conclusion: robots are defined by how they stop. The same equation applies to a mobile suit in space, a triple axel on the ice and a cheap servo on my desk. AMBAC keeps being fun.

## References

- Y. Hanyu, "Feasibility study on the use of a wireless inertial-sensor motion capture system in figure skating" (in Japanese), *Ningen Kagaku Kenkyu* (Human Sciences Research), Supplement, 1–7, 2021.
- P. de Leva, "Adjustments to Zatsiorsky–Seluyanov's segment inertia parameters," *J. Biomechanics*, 29(9), 1223–1230, 1996.
- K. Knoll, F. Hildebrand, "Optimum movement co-ordination in multi-revolution jumps in figure skating," *ISBS'98 Proceedings*, II, 217–221, 1998.
- D. King, A. Arnold, S. Smith, "A biomechanical comparison of single, double, and triple axels," *ISBS Proceedings*.
- L. Lategan, "Normative isokinetic peak torque values of the shoulder, elbow and forearm (young South African men)," *Isokinetics and Exercise Science*, 19, 23–32, 2011.
- J. M. Soucie et al., "Range of motion measurements: reference values and a database for comparison studies," *Haemophilia*, 17, 500–507, 2011.
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`sims/bangai03_axel_arms.py` to `bangai08_contact_blind.py`, `docs/16` to `docs/22`)
