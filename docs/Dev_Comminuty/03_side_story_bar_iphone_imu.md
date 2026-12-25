---
title: "[Side Story] One Aluminum Bar and Two iPhones: Does My Home-Made Rigid-Body Simulator Match Reality?"
tags: [python, iphone, physics, simulation]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F273, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> **This article is a draft.** The experiment has not been done yet. Theoretical predictions, the procedure and the error-budget plan are written first; measured values are left as **[not measured]**. I will fill them in and publish after measuring.

> A side story of the series. In the main articles I tested Gundam's AMBAC (changing attitude by the reaction of the limbs) with CPU-only simulation, without a robot or a GPU ([entry article](DEVTO_URL_01)). In this side story I finally use a **real object**.

## Why a side story?

One thing has been bothering me about the simulations in the main series: **they have never been compared with reality.**

So far I have validated the simulator in two layers:

1. **Reference model**: equations written by hand (Python). The answers are known.
2. **Simulation field**: the MuJoCo physics engine, assembling machines from a parts list.

These two agreed to several decimal places (−16.0356° vs −16.0356° for the arm swing). But both stand on the same assumption: "this is how a rigid body should move". Whether that assumption matches reality can only be checked against **a third layer: a real object**.

Moreover, in the main series' calibration it turned out that **the virtual robot's own integrator (the simulator itself) produced a systematic error of +1–2 %**. The simulator can itself be a source of error. That's exactly why I want to firm up the ground first with the simplest real object whose answer is known.

I can't afford a robot. But **I do have an aluminum bar and the iPhones at hand.**

## What you need

| Item | Spec | Role |
|---|---|---|
| Aluminum angle | 20 × 20 × 2.0 mm, 1 m long, about 204 g | The rigid body |
| iPhone SE (3rd gen.) × 2 | about 144 g, 138.4 × 67.3 × 7.3 mm | IMU (accelerometer + gyro), and weights |
| phyphox | Free app; records raw sensor data and exports CSV | Recording |
| Kitchen scale | 1 g resolution | Weighing |
| Tape measure, drill, bolt | Drill a hole about 2 cm from one end as the pivot | Pendulum pivot |
| Double-sided tape, cable ties | Fixing the iPhones | |

The mass of the angle, from the cross-section {% katex inline %}2\times20\times2-2^2 = 76\ \mathrm{mm^2}{% endkatex %} and density 2.70 g/cm³, is {% katex inline %}76\times10^{-6}\times1.0\times2700 \approx 0.205{% endkatex %} kg, in good agreement with the catalog's ~204 g.

Here's an important observation: **one iPhone is 144 g, two are 288 g — heavier than the bar (204 g).** So the iPhones are not "sensors attached to the bar" but **most of the rigid body**. In the simulator they must go in as one rigid body assembled from the bar and two iPhones. This is the smallest real-world version of the main series' "assemble a machine from a parts list".

## What we check

Two properties with known answers that hold precisely because it is a rigid body.

### Experiment A: moment of inertia from the pendulum period

Use the hole near one end as the pivot and swing the bar gently in a vertical plane (a physical pendulum). With moment of inertia {% katex inline %}I{% endkatex %} about the pivot, total mass {% katex inline %}M{% endkatex %}, and distance {% katex inline %}d{% endkatex %} from the pivot to the center of mass, the small-amplitude period is

{% katex %}
T_0 = 2\pi\sqrt{\frac{I}{M g d}}.
{% endkatex %}

At larger amplitude {% katex inline %}\theta_0{% endkatex %} the period lengthens slightly, {% katex inline %}T \approx T_0\left(1 + \theta_0^2/16\right){% endkatex %} (+0.19 % at 10°).

{% katex inline %}I{% endkatex %} can be computed from the parts. With the pivot at {% katex inline %}h{% endkatex %} from the end and the iPhone centers at {% katex inline %}r_1, r_2{% endkatex %} from the pivot,

{% katex %}
I = \underbrace{\frac{m_b L^2}{12} + m_b\left(\frac{L}{2}-h\right)^2}_{\text{bar}} + \sum_{i=1,2}\left[\underbrace{\frac{m_p(a^2+b^2)}{12}}_{\text{iPhone itself}} + m_p r_i^2\right]
{% endkatex %}

({% katex inline %}a, b{% endkatex %}: the iPhone's length and width, mounted with the screen parallel to the plane of swing).

**Predictions** ({% katex inline %}h = 0.02{% endkatex %} m, {% katex inline %}g = 9.80{% endkatex %} m/s²):

| Configuration | {% katex inline %}I{% endkatex %} [kg·m²] | {% katex inline %}M{% endkatex %} [kg] | {% katex inline %}d{% endkatex %} [m] | Predicted {% katex inline %}T_0{% endkatex %} [s] | Measured {% katex inline %}T{% endkatex %} [s] |
|---|---|---|---|---|---|
| Bar only (reference: ideal value without iPhones) | 0.0640 | 0.204 | 0.480 | 1.623 | [not measured] |
| iPhones at 0.30 m and 0.90 m | 0.1942 | 0.492 | 0.550 | 1.700 | [not measured] |
| iPhones at 0.48 m and 0.95 m | 0.2277 | 0.492 | 0.618 | 1.738 | [not measured] |

*In the actual comparison, always include the iPhone used for recording*

Changing the configuration changes the period by only about 5 %. So **I want to measure the period to 0.1 %**. Recording 20 periods with the phyphox gyro (about 100 Hz) and interpolating the zero-crossing times should get below 0.05 % per period (this, too, is an estimate until measured).

### Experiment B: when rotated, are both angular velocities equal, and is centripetal acceleration proportional to distance?

Hold the bar horizontal and rotate it about the pivot (by hand or on a turntable). For a rigid body,

- the **angular velocity {% katex inline %}\omega{% endkatex %} of both iPhones is equal** (wherever they are attached), and
- the centripetal acceleration is {% katex inline %}a_c = \omega^2 r{% endkatex %}, **proportional to the distance {% katex inline %}r{% endkatex %} from the axis**.

For example, at 0.5 rev/s ({% katex inline %}\omega = \pi{% endkatex %} rad/s), the iPhone at 0.30 m sees 2.96 m/s², and the one at 0.90 m sees 8.88 m/s².

| Quantity | Prediction | Measured |
|---|---|---|
| Ratio of {% katex inline %}\omega{% endkatex %} of the two phones, {% katex inline %}\omega_2/\omega_1{% endkatex %} | 1.000 | [not measured] |
| Ratio of centripetal accelerations {% katex inline %}a_{c2}/a_{c1}{% endkatex %} | {% katex inline %}r_2/r_1 = 3.00{% endkatex %} | [not measured] |
| Slope of {% katex inline %}a_c{% endkatex %} vs {% katex inline %}\omega^2{% endkatex %} (phone 1) | {% katex inline %}r_1 = 0.30{% endkatex %} m | [not measured] |
| Slope of {% katex inline %}a_c{% endkatex %} vs {% katex inline %}\omega^2{% endkatex %} (phone 2) | {% katex inline %}r_2 = 0.90{% endkatex %} m | [not measured] |

The {% katex inline %}r{% endkatex %} obtained from the slope of {% katex inline %}a_c{% endkatex %} vs {% katex inline %}\omega^2{% endkatex %} should differ slightly from the tape-measured position, because **the iPhone's accelerometer is not at the center of the body**. This offset is exactly a calibration value — "the IMU mounting position" — and I will obtain it with the main series' kinematic-fit approach, fitting {% katex inline %}r{% endkatex %} and the sensor bias simultaneously.

## How to compare with the simulator

1. **Write the bar and the two iPhones into the parts list (JSON).** Masses from the scale, dimensions from the tape measure.
2. **Run the same motion in MuJoCo.** For Experiment A, release from the initial angle; for Experiment B, drive it with the measured {% katex inline %}\omega(t){% endkatex %}. Use the RK4 integrator (the lesson of the main series).
3. **Place virtual IMUs inside the simulator**, recording acceleration and gyro at the same positions and sampling as the iPhones.
4. **Run the same analysis on both measurement and simulation**: period, ratio of {% katex inline %}\omega{% endkatex %}, slope of {% katex inline %}a_c{% endkatex %} vs {% katex inline %}\omega^2{% endkatex %}, with the same script.
5. **Judge the difference divided by the error.** Don't decide "match / no match" by eye; use pull {% katex inline %}= (\text{measured} - \text{predicted})/\sigma{% endkatex %}.

The comparison script is `sims/bangai01_bar_imu.py`; measured CSVs go in `data/bangai01/` (layout in `data/bangai01/README.md`). Before the bar arrives, I tested the analysis itself on **synthetic data with a known answer** (CSV in the same format as phyphox).

- Experiment A fits the solution of the pendulum equation to both gyros together with the sensor calibration (biases, orientation and scale of phone 2, clock offset and rate between the phones). Like the kinematic fit of the main series, it returns estimates, errors and χ² at once, and also updates sequentially every few periods.
- Experiment B treats the angular velocity at every sample as an unknown (squaring a noisy {% katex inline %}\omega{% endkatex %} and regressing on it is biased).
- Running 60 synthetic datasets each, the pull standard deviation is about 1 (pendulum 0.88, rotation 1.0–1.2). Ignoring the time correlation of the noise widens the pendulum pull to 1.5, i.e. the error would be underestimated by a factor of 1.5.

## Error budget (plan)

As in the main series, split into statistical, computational and systematic. Numbers are prior estimates, to be replaced after measuring.

| Type | Source | Estimated effect on the period |
|---|---|---|
| Statistical | Reading zero-crossing times (~100 Hz, 20 periods) | about 0.05 % |
| Systematic | Weighing (±1 g) | about 0.1 % |
| Systematic | iPhone position (±1 mm, phone at 0.90 m) | about 0.07 % (0.13 % in {% katex inline %}I{% endkatex %}) |
| Systematic | Pivot position and hole play (±1 mm) | about 0.1 % |
| Systematic | Amplitude correction (+0.19 % at 10°) | about 0.01 % residual after correction |
| Systematic | Pivot friction and air drag (slightly lengthen the period) | estimate from damping [not measured] |
| Systematic | Bending of the bar (rigid-body assumption) | check with the rotation experiment [not measured] |
| Systematic | Gravitational acceleration (≈9.798 m/s² near Tokyo) | use the local value, below 0.01 % |
| Computational | MuJoCo integrator and time step | RK4, compare 0.1 ms and 0.5 ms |

The angle's own cross-section inertia (the thickness effect) is about 0.02 % of the total and negligible.

What the synthetic tests taught me (numbers from synthetic data):

- The gyro fit pins the period down to **about 0.001 %**, about 4 times better than reading zero crossings (0.004 %).
- The **prediction from the parts list is far coarser** than the measurement. The largest term is **how far each iPhone's center of mass sits from the center of its outline** (±3 mm assumed gives 0.12 % in the period). Balance the phone on a ruler edge to measure it.
- The clock rate of the iPhone itself (±50 ppm assumed) contributes 0.005 % and cannot be determined inside this experiment.
- Assembling the same parts list in MuJoCo reproduces the moment of inertia to 15 digits; the period error is below {% katex inline %}10^{-11}{% endkatex %} with RK4 and {% katex inline %}10^{-7}{% endkatex %} with implicitfast (0.5 ms). The integrator error that hurt the main series does not matter here (there, a tiny violation of angular-momentum conservation was amplified 100-fold along a poorly determined direction).

## Results

[not measured]

## Discussion

[not measured]

Three things I want to see:

- **How far does the rigid-body assumption hold?** A 1 m aluminum angle should bend when spun fast. The rotation rate at which the ratio of {% katex inline %}\omega{% endkatex %} starts to deviate from 1 gives the range in which it can be treated as rigid.
- **Which is larger, the simulator's error or the measurement error?** In the main series, the simulator's own integrator was a source of systematic error. Now I check that against a real object.
- **Can IMU calibration values (mounting position, bias) be obtained by kinematic fit?** This is the first step toward calibrating a real machine.

## Next: real AMBAC

Once the ground is firm with a rigid body and IMUs, the next experiment is to **sit on a swivel chair and swing this bar instead of a limb**. With one iPhone on the chest recording the body's heading and the bar's iPhone recording the "arm" motion, the main series' basic equation {% katex inline %}\dot\theta = -\Gamma(q)\,\dot q{% endkatex %} and the net rotation per loop (the geometric phase) can be checked with a real object. It's also fun that the friction of the chair's axle plays the role of the main series' "friction threshold under the machine".

I can't become an astronaut or a mobile-suit pilot, but **on a swivel chair I can test AMBAC with my own body**.

## References

- phyphox (RWTH Aachen University): https://phyphox.org/
- Code and numbers of the main series: https://github.com/okamasaya/simulation_AMBAC
