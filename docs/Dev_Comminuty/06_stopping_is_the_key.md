---
title: "Robots Are Defined by How They Stop: Figure-Style Ankles, Double-Jointed Knees and Agito's Two Weapons in Simulation"
tags: [physics, simulation, mujoco, python]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F277, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> Part of the AMBAC series. Starting from Gundam's AMBAC (changing your attitude through the reaction of swinging your arms and legs), I have been asking what CPU-only simulations, with no real robot and no GPU, can tell us about physical AI ([entry article](DEVTO_URL_01)). In the previous side story I found that the hard part of a triple axel with arms overhead is the control that **stops and holds** the arms ([previous article](DEVTO_URL_05)). All code, numbers and pre-registration documents are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

> This time I ran seven studies in one go and arrived at a single conclusion: **in a world with inertia, stopping is the key.**

## Introduction: stopping is harder than moving fast

When we talk about robot performance we tend to ask how fast it moves or how much force it produces. The wall this series kept hitting was the opposite one.

- Ground arm: what disturbed the vehicle was the reaction force when the arm was **stopped** (stage 13). Splitting the job between parts, with a motor to move and an MR brake to stop, gave both speed and safety (stages 15 and 17).
- Triple axel: holding the arms overhead is actually an advantage. The hard part was moving and holding the arms during the rotation, then timing when to **stop** (side stories 03–08).

So this time I tested that idea seriously. The topics were **delay** in a walking robot, **the ankle and toes**, **deep crouching poses**, and something that looked like a detour but turned out to be the heart of the matter: **the two weapons of Kamen Rider Agito's Trinity Form**.

Fair warning: about halfway through this becomes a post about tokusatsu (Japanese live-action hero shows) and articulated figures. It covers the ankles of S.H.Figuarts *Shinkocchou Seihou* (the premium, "real-bone" line of Bandai action figures), the double-jointed knees of Gunpla RG (Real Grade) kits, Kamen Rider Kuuga's landing after a kick, and Kamen Rider Ryuki's crouch before a kick. All of it is simulated in earnest. Here is a taste:

![The mock taking the Ryuki and Kuuga stances](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art06_poses.gif)
*The two on the left take a deep crouch inspired by Kamen Rider Ryuki's wind-up before a kick, one with a human-like knee and one with a double-jointed knee. The one on the right stands on one leg, like Kamen Rider Kuuga landing after a kick. The upper body is just a box, but all three balance on their own and come back up without falling (1.5x speed).*

It may look plain, but sinking deep and stopping without falling is hard for a robot. The rest of this article is about why.

## What I did

The tools are the same as before.

- A **MuJoCo** biped (CPU only): thigh and shank 0.45 m, about 97 kg in total, legs driven by position servos (limit 250 N·m).
- **Pre-registration**: before running, the hypotheses and the rules for what counts as "supported" are committed to Git as documents and scripts. Hypotheses that failed are reported as they are.
- **Numerical ensembles**: more on this below. This was the most painful lesson of the round.

### 1. Delay: the centre of mass that could not be stopped (stage 31)

The footstep-placement MPC from the previous stage assumed that **the centre of mass moves exactly as commanded**. In reality it is moved by position servos, so it lags. The MPC mistook that lag for being pushed, accumulated the error and fell over.

So first I measured the lag. Fitting the path from command to actual centre of mass with a first-order lag {% katex inline %}\tau\dot c + c = g\,r{% endkatex %}:

- **Fore-aft**: {% katex inline %}\tau = 52 \pm 3{% endkatex %} ms. The residual drops by 65%, and it agrees with the 56 ms measured while standing. The model fits well.
- **Lateral**: the residual drops by only 5%. This axis is dominated by the large sway as the support foot changes every step, so it was never a "lagging follower" in the first place (F96).

With **LEAD**, which moves the target ahead by that lag, push recovery rose from 0.24 to 0.32. The robot survives 3 of 5 pushes of 50 N·s forward and 4 of 5 pushes of 40 N·s sideways (previously 0).

![MPC that accounts for servo lag](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field31_mpc_delay.png)

I would have liked to celebrate, but then something happened.

**Changing only the tolerance of the quadratic-programming solver from {% katex inline %}10^{-6}{% endkatex %} to {% katex inline %}10^{-8}{% endkatex %} flipped the outcome of 6.8% of the 148 test items.** The score difference was −0.036, more than half of LEAD's gain (+0.050). I had pre-registered that "if numerical error exceeds half the effect, the result is downgraded", so **the verdict became "undecided"** (F97).

This in a simulation that uses no random numbers and returns deterministic values. Closed-loop walking turned out to be close to chaotic: tiny numerical differences flip outcomes. **A single run means nothing; only rates mean something.** From here on, every study is evaluated as the average of two runs with slightly different numerics.

The other big finding was **sensing delay**. Delaying the measurements by just 20 ms cost 0.2 points, and at 50 ms the robot could not walk. What broke was not the MPC but the "ankle strategy" that reacts to centre-of-mass error every 10 ms. **The faster the brake, the more vulnerable it is to delay.**

### 2. A Shinkocchou-style ankle and toes that give way (stage 32)

At this point a remark of mine pulled the story into tokusatsu: "The ankle really is complicated. Let's picture the Figuarts Shinkocchou line, including driven toes."

On a Shinkocchou figure, the base of the ankle ball joint has one more movable stage, and the toes are a separate hinged piece. That is why the sole stays flat on the floor even in a wide stance. The human foot also has a two-stage ankle (talocrural and subtalar joints) and the toe base joints (MTP joints). I put these into MuJoCo.

- Ankle: two-stage ankle with the roll axis lowered by 3 cm, plus yaw (±30°).
- Toes: a hinge 8 cm in front of the ankle. The servo is an order of magnitude softer than the leg servos, with a 60 N·m limit.

![Shinkocchou-style foot](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field32_foot.png)

The prediction was "adding toes alone changes nothing." The result: **the walkable range widened from 0.59 to 0.71** (3.1 SE; prediction rejected, F101).

Why? Isolating the causes one by one, **the gain vanished as soon as I lifted the toe torque limit from 60 N·m to 250 N·m**.

Putting the whole body weight on the toe tip takes about 66 N·m, above the 60 N·m limit. So when a large force arrives, the toe **saturates and bends**. Instead of the whole foot starting to roll over its front edge, the toe bends at its base and the toe pad keeps supporting the body. What helped was not a *driven* toe but **a toe that gives way under excessive force**.

That is exactly what an articulated figure's toe does. It is a friction joint that holds a pose and gives way when forced. It is a fun coincidence that, in a foot modelled on Shinkocchou figures, the most effective feature was this "give".

**A servo's torque limit is not only a performance figure ("it can produce this much"). It is also a design variable ("it gives way here").**

It is not free, though. With all the joints in, the walkable range widened to 0.79, but push recovery dropped from 0.32 to 0.23. I believe this is because the MPC constraints do not know that the robot is standing only on the toe pad once the heel lifts (F102).

### 3. Crouching and holding still: double-jointed knees and ligaments (stages 33–35)

Next the robot stops walking: first a squat in place, then **poses** that hold still in a deep stance. There were two targets.

- **Ryuki**: the deep, wide crouch before the kick.
- **Kuuga**: the landing after the kick, on the toes of one foot.

An easy reference for human range of motion is the work of tokusatsu suit actors. And to ask whether a robot can go beyond that limit, I tested the **double-jointed knee** familiar from Gunpla RG kits and high-end articulated toys.

![Squat](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field33_squat.png)

**Squat (stage 33)**: with the heels down, the robot stopped at 50° of ankle dorsiflexion. Leaning the trunk forward, it stopped at 120° of hip flexion. The deepest squat was the one with **heels raised, standing on the toes** (knee up to 140°). Ryuki's crouch needs toes after all.

However, the only support is a toe pad 7 cm long, so the robot is weak against fore-aft pushes, and shifting the centre of mass by 2 cm costs 0.3 points (F110).

**Double-jointed knee (stage 34)**: what stops a human knee is less the joint itself than **the back of the thigh meeting the calf**. A double-jointed knee puts a link between two hinges and keeps the flesh apart.

![Double-jointed knee](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field34_double_knee.png)

In the first test, though, **the double-jointed knee went 3 cm *less* deep than the human knee**. The stop was neither the knee nor the flesh but **the ankle halfway down** (F112). Because the link makes the thigh and shank shorter, the ankle hit 50° before the heel lifted.

Changing the path so that the heel lifts from the start of the descent let the knee fold to 160–169° and the robot squat **11–14 cm deeper than the human knee**. **Depth is set not only by the pose but by the path you take to get there.** Also, in the same pose the double-jointed knee needs 12% less knee torque and is more robust to pushes and individual variation. RG's double joints are no gimmick.

**Ligaments and poses (stage 35)**: then came my next remark: "The double joint is a way to widen the range, but maybe we also need protection against over-bending, like a ligament."

So I added a "ligament" to the knee that engages 20° before the end of the range (a quadratic spring plus damping in the bending direction only). The controller does not know it exists.

![Kuuga and Ryuki poses](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/field35_poses.png)

The movie at the top of this article shows these poses. All three knees have the ligament.

- **Human knee + ligament**: it really did stop over-bending, and Ryuki's lowest point became 5 cm shallower. It worked as a stopper.
- **Double-jointed knee + ligament**: depth unchanged, but **at the bottom the ligament carries 289 N·m of the load**, the knee servo works less, and success under individual variation rose from 0.75 to 0.90.

The stopper did more than stop. It became **a place to rest your weight at the bottom**, in the same way a person can sit in a deep squat and rest. And once the double-jointed knee crouches deep, the next wall is ankle roll (1° left before 30°). Open up the knee, and the ankle is next.

Kuuga's one-leg stance puts twice the load on one knee, so it is limited **by the knee servo's torque limit rather than by joint range**, and it ends up 34–35 cm shallower than Ryuki (F116). Landing on the toes of one foot succeeded only 40–60% of the time regardless of drop height, and almost every individual whose upper-body centre of mass was shifted backward sank backward (F119).

And here is the interesting part. **Making the toe stronger (250 N·m) made landing worse** (success −0.35, F121). A toe that does not give way takes the impact on a small area and the upper body gets thrown. As in stage 32, I think **the yielding toe acts as a fuse that lets the impact pass** (this is an interpretation, not yet verified).

### 4. The last decision in a triple axel: delay narrows the "window" (side story 09)

In the previous 3A study, re-choosing when to open the arms before landing absorbed take-off errors. That was the upper bound where the skater knows their own state perfectly. This time I added sensing error and delay.

![Sensing error and delay](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai09_sense_delay_en.png)

- The best decision time is in the middle (around 0.40 s), with a gain of +10 points.
- **Delay barely lowers the best success rate; instead it narrows the "window of good decision times" from 250 to 50 ms.** My prediction, "just decide earlier by the amount of the delay", was wrong (F91).
- **Sensing quality matters more than delay.** A bias of feeling the rotation 3% faster halves the gain, and it is invisible within a single jump. The only fix is to jump many times and correct it, in other words to learn.

The interesting part is that this is the opposite of walking (stage 31). For a single decision, delay only narrows the window. In walking, where the brake is applied continuously every 10 ms, delay turns directly into instability. **Whether stopping is a single decision or continuous braking reverses where the sensor budget should go.**

### 5. Trinity Form's two weapons: the wrist that stops them (side story 10)

Kamen Rider Agito's Trinity Form holds two weapons of different length: the Flame Saber in the right hand and the Storm Halberd in the left. The suit actor reportedly said they were "hard to handle because the lengths differ" (source not yet confirmed).

From the AMBAC point of view, this is the question **"when two arms with different inertia move at once, what reaction is left on the body, and can it be cancelled?"** The answer applies directly to robots that handle tools of different length with both arms.

- Dimensions: estimated from photos I took at an Agito exhibition, using the grip thickness as the scale. Saber 0.91 m, Halberd 1.65 m (ratio 1.8).
- Mass: not published, so three cases: filming props (0.6 / 1.2 kg), aluminium, and steel.
- Arms: 8 degrees of freedom per side. **The wrist has no long-axis rotation; rotation comes from the forearm and upper arm.** This models my own note directly: "the wrist covers roughly 180°, and rotation comes from the forearm and upper arm."

![Trinity Form weapons](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/bangai10_trinity_en.png)

![The mock swinging two weapons](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/art06_trinity.gif)
*The mock in motion (1/4 speed, nominal body, prop weights). Left to right: same direction, opposite directions, and opposite with the halberd swing scaled to 0.6. The computed model has no visible shapes, so the joints and weapon ends are joined with sticks for the drawing.*

| Material (Saber/Halberd) | Fastest Saber swing | Fastest Halberd swing | Ratio | Tip error |
|---|---|---|---|---|
| Props 0.6/1.2 kg | 0.55 s | 0.87 s | 1.58 | 9.6 cm |
| Aluminium 0.85/1.65 kg | 0.64 s | 1.01 s | 1.58 | 8.9 cm |
| Steel 1.3/3.0 kg | 0.76 s | 1.35 s | 1.78 | 9.7 cm |

- **The limit was the wrist, not the shoulder**, and specifically at the end of the swing, on the side that **stops** the weapon's rotation. Shoulder and elbow stay at 40–60% of their limits. I had predicted that the shoulder would limit the Saber and was wrong (F125).
- Swinging both weapons the same way, the reaction itself is small enough for the feet to hold (36% of the friction limit). But the trunk turns about 5°, and **the Saber's tip moves about 10 cm**. What "hard to handle" really means is less the size of the reaction and more **the mismatch in tempo and the drift in aim**.
- **AMBAC can cancel it**: when swinging in opposite directions, scaling the heavier Halberd's swing to **0.6×** cuts trunk rotation by 87% and the tip error to 0.3 cm. **Move the part with more inertia by less.** The same idea as a mobile suit in space turned up inside a sword fight.

Historical two-weapon styles (Miyamoto Musashi's long and short swords, rapier and dagger) put the longer, heavier weapon in the dominant hand, which agrees with this answer (this is discussion only; I did not compute it).

## Where things stand: in a world with inertia, stopping is the key

Lining up the seven studies, the limit was always on the **stopping** side, never on the moving-fast side.

| Scene | What is stopped | What became the limit | Recovered by control | Taken on by structure |
|---|---|---|---|---|
| Ground arm | The swung arm | Reaction force when stopping | Changing how to stop | Motor + MR brake |
| 3A | Arms and rotation | Force to move arms mid-rotation, timing of opening | Decision timing, learning the bias | Holding by contact / clasped hands |
| Walking | Pushed centre of mass | Servo and sensing delay | Identifying the lag and leading it | Yielding toes |
| Deep poses | Lowered body weight | Range, path, knee torque | Choosing the path | Double-jointed knee, ligament |
| One-leg landing | Impact of the drop | Fore-aft centre-of-mass error | (not started) | Yielding toes, ligament damping |
| Two weapons | Swung weapons | Wrist (stopping side) | Sharing the swing by inertia ratio | Swinging through, longer one in the dominant hand |

Complex motion is **fast, slow and stop**, each optimised for its purpose and joined together. The 3A is "move a lot while slow, hold while fast, stop at the end." Sword choreography is "move the heavy one less, swing through, don't stop with the wrist." A deep squat is "choose the path down, and let the structure carry the bottom."

Seen this way, we can separate **how much to ask of physical AI (control) and which parts of the body's structure to redesign**.

- **Ask of control**: judging when and how hard to stop, identifying and leading delays, learning sensing biases, and sharing work between left and right according to the inertia ratio.
- **Take on in structure**: dedicated stopping parts, over-bending stoppers, joints that give way under excessive force, and double joints that redistribute torque.
- In particular, **the farther a joint is from the body (wrist, toes), the weaker its stopping force, and that is where the limit appears first**. Brakes that rely on fast feedback are vulnerable to delay, but passive parts such as stoppers, damping and frictional give have no delay at all.

### What did not work (excerpt)

These seven studies produced **39** things that did not work (F90–F128). A few of them:

| # | What I tried | What happened and why |
|---|---|---|
| F91 | Predicted the best time moves earlier by the delay | Delay changed the width of the window, not the best time |
| F97 | Tell apart a 0.05 difference with single runs | The solver tolerance alone flipped 6.8%. Switched to numerical ensembles |
| F101 | Predicted adding toes changes nothing | A toe that gives way at 60 N·m helped |
| F108 | Judged success as "did not fall" | Counted as success even when the centre of pressure kept oscillating between heel and toe |
| F111 | Took gravity-compensation torques by array order | With the Shinkocchou foot, the right leg got torques shifted by one. The closed loop absorbed it, so the results alone did not reveal it |
| F112 | Compared heel-raise plans as they were | The double-jointed knee stopped at the ankle halfway down. Depth is set by the path |
| F121 | Predicted stronger toes make landing safer | Success dropped by 0.35. A toe that does not give way cannot let the impact pass |
| F125 | Predicted the shoulder limits the Saber | It was the wrist. The wrist is what stops the weapon's rotation |

The scariest one was F111. Even with one torque shifted, the closed loop and stiff servos absorbed it and **it still moved**. After the fix, one squat verdict flipped. **Moving does not mean correct.**

### On errors

- **Statistical**: bootstrap over test items gives score-difference SEs of 0.02–0.05. Jumps and weapons use 200 Monte Carlo runs.
- **Computational**: as above, closed-loop outcomes flip by 3–20% with numerical details, and deeper poses are more sensitive. This was the biggest lesson of the round.
- **Systematic**: the large ones are the toe limit, the centre-of-mass position over the toe pad (±2 cm costs 0.3 points), the delay estimate (over-estimating by 2× costs −0.18; under-estimating is safe), wrist strength, and the real mass of the weapons. Joint ranges and flesh contact are assumptions based on human ranges.

Full numbers and every failure are in the full paper (10th edition, 45 pages, in Japanese) and in this round's letter (5 pages, in Japanese).

## After this article (December 2026)

I kept pushing on the same question, this time to the limits and past them. They now have their own articles: [#8 Beyond the limits](DEVTO_URL_08), [#9 Hammer throw](DEVTO_URL_09), [#10 Trans-Am and V-MAX](DEVTO_URL_10), [#11 Superhero landing](DEVTO_URL_11) and [#12 Sharing out the braking](DEVTO_URL_12). The Japanese notes linked below have all numbers, failures and pre-registrations.

- **Beyond the joint limits (stage 36)** ([docs/31](https://github.com/okamasaya/simulation_AMBAC/blob/main/docs/31_beyond_limits.md)): the angle a joint must keep in reserve to stop is {% katex inline %}\theta_m = \omega t_d + I\omega^2/(2\tau){% endkatex %}. At ordinary speeds with a 50 ms delay, **the delay term is the larger one in every joint** (of the landing knee's 31°, 26° is delay). Cutting the delay to 20 ms halves the knee's reserve (31° → 15°), while 1.5× more muscle only brings it to 29°. Delay-free passive structures (ligaments, stoppers) are the answer. For the whole body, balance fails before the structure does.
- **A robot hammer throw past 85 m (side story 12)** ([docs/32](https://github.com/okamasaya/simulation_AMBAC/blob/main/docs/32_hammer_throw.md)): a release speed of about 29 m/s pulls on the robot with 3.5–3.9 kN, far more than foot friction can hold, so the body must counter-orbit the hammer. A stiff, position-controlled counter-orbit never worked; letting the upper body and hammer orbit freely did. Balance, not speed, sets the limit.
- **Gundam 00's Trans-Am, "3× performance" (side story 13)** ([docs/33](https://github.com/okamasaya/simulation_AMBAC/blob/main/docs/33_transam.md)): 3× torque buys only 1.73× speed; 3× speed needs 9× torque and 27× power. The delay term grows with speed, so the pilot's reaction must get 3× faster too. And a fast squat needs more than 1 g downward, which gravity cannot give: a "gravity wall".
- **Layzner's V-MAX in zero g (side story 14)** ([docs/34](https://github.com/okamasaya/simulation_AMBAC/blob/main/docs/34_vmax.md)): AMBAC itself does not care about speed (the attitude change is the same at every speed). The limit is the **unplanned stop**: with a 50 ms delay the overshoot grows from 12.7° to 44.6° as speed rises. Plan the stop as well as the motion.
- **The superhero landing (side story 15)** ([docs/35](https://github.com/okamasaya/simulation_AMBAC/blob/main/docs/35_hero_landing.md)): the height at which half of the landings succeed is 1.49 m on two feet, 0.38 m for a three-point landing that lands feet first, and below 0.25 m for the film-style knee-and-fist landing, where the wrist and kneecap fail within a few milliseconds because there is no stopping distance.

- **Sharing out the braking (stage 37)** ([docs/36](https://github.com/okamasaya/simulation_AMBAC/blob/main/docs/36_brake_allocation.md)): when an arm with a saber must stop, the main enemy is the joint that is not moving by itself. Braking the shoulder hard whips the elbow past its range; sharing the braking over all joints with the mass matrix cuts elbow overshoots from 86 to 18–34, and equal weights for every joint are safer than favouring the joints nearest their end. At twice the speed, the wrist hits its hard end whatever the allocation: that is a job for structure (a long, speed-dependent "ligament" helps), not for control.

Every one of them came back to the same place: **the stop, and the delay before it**.

## Next

- **"Natural braking" for a tank-type robot**: should the drive unit itself brake, or should we apply a gentle reverse acceleration? I will look for the best way to stop, starting with the structurally simple tank type.
- **Back to humanoid joints**: then compare which body parts should carry the functions of stopping, catching and giving way (stoppers, damping, yielding joints, dedicated stopping parts).
- **Robots with individual variation learning from a reference motion**: the best ankle-strategy gain, delay estimate, toe limit and centre-of-mass position all change with body weight, feet and sensing delay. I want to try letting each robot choose its own through repeated trials.
- **One more stage for the ankle**: ankle roll ran out first in Ryuki's crouch. The Shinkocchou ankle still has more to give.

A series that started with moving fast turned, before I noticed, into a series about how to stop. A mobile suit, a 3A on the rink, Kuuga's landing and Trinity Form's swordplay all struggle at the same place in a world with inertia. AMBAC really is fun.

## References

- S. Kajita et al., "Biped walking pattern generation by using preview control of zero-moment point," *ICRA*, 2003.
- A. Herdt et al., "Online walking motion generation with automatic footstep placement," *Advanced Robotics*, 24(5–6), 719–737, 2010.
- P. de Leva, "Adjustments to Zatsiorsky–Seluyanov's segment inertia parameters," *J. Biomechanics*, 29(9), 1223–1230, 1996.
- K. Nishiwaki et al., "Toe joints that enhance bipedal and fullbody motion of humanoid robots," *ICRA*, 2002 (an example of a humanoid with toe joints; contents not checked).
- Code, numbers and pre-registration documents: https://github.com/okamasaya/simulation_AMBAC (`sims/field31_mpc_delay.py` to `field35_poses.py`, `bangai09_sense_delay.py`, `bangai10_trinity.py`, `docs/23` to `docs/29`)
- Full paper: `report/fullpaper/AMBAC_fullpaper.pdf`; letter: `report/letter/letter_stop.pdf`
