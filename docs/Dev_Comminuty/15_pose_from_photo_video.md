---
title: "From One Photo or Video to a 3D Figure's Pose, Then Asking Physics \"Can It Stand?\" (MediaPipe Inside Joint Ranges)"
tags: [mediapipe, python, godot, simulation]
published: false
ai_disclosure_level: some_ai
series: "AMBAC: Physical AI on a CPU"
---

> **About this series.** I am turning the simulations in this series into a physics toolkit that I plan to release. It is still being verified, so it has no public name yet. These articles are the proof-of-concept log behind it: studies on an ordinary CPU, with no real robot and no GPU. What they taught me (where stopping sets the limits, the log of what failed, F1–F277, and the rules in the toolkit's draft spec) is what the toolkit is built on. Articles introducing the toolkit itself will continue in this same series. **Comments and opinions are very welcome**, especially on the design and on how I verify things.

> The AMBAC series continues ([entry article](DEVTO_URL_01)). Last time ([14](DEVTO_URL_14)) I checked Ryuki's stance, Kiva's leg raise and All Might's landing with a prototype pose-check app. The most useful lesson there was **when borrowing a pose, first turn a photo of it into numbers**. This time I build that step into the app: **copy a person's pose from one photo or a video onto a 3D figure, and check with physics whether it can stand.** Every failure (F231–F241, eleven of them) is included. Code and records are on [GitHub](https://github.com/okamasaya/simulation_AMBAC).

## Introduction: fix a misread shape in one round, from the photo

In side story 16 I first computed Ryuki's stance as "a deep squat, 0.40 m between the ankles" and the photo showed 1.1 m (F227). For Kiva, I leaned the torso 25° until the CG showed "the upper body doesn't move at all" (F228). Both **passed in one round once I had the photo**.

So why not read the pose from the photo itself? Instead of reading numbers by hand:

1. read the joint positions of the person in the photo,
2. copy them onto my own 3D figure (which has joint ranges and masses),
3. run the same physics checks as before: can it stand, can it hold?

Then one button answers "**does this photo's pose work with this body, and if not, which joints are short and by how much?**"

This is what it looks like when it works:

![Playback example (synthetic point stream, rest → Ryuki's stance)](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/app_video_ryuki_en.gif)
*The figure sinks into Kamen Rider Ryuki's stance before a kick. At first the app says it can stand (green). When the hips go fully down, the verdict turns to "falls" (red): with an ordinary person's flexibility, this stance cannot be held. (Instead of a real person's video, this plays a stream of points made from the figure.)*

For reading joints from a photo, I (the author) looked into the options and settled on MediaPipe as the realistic choice today. MediaPipe Pose (Google, Apache-2.0) gives the 3D coordinates of 33 body landmarks (hip-centred, in metres) from a single photo on a CPU. The real problem is steps 2 and 3: **how to turn 33 points into the figure's joint angles.**

Conclusions first:

- Solve a least-squares fit of **limb directions, not positions**, **inside the joint ranges**. In a round trip with synthetic 33 points, the limb direction error is 0.12–0.16°.
- Directions alone lift one foot off the floor even when both feet are planted in the photo, and the check says "falls" (−73 cm). Adding **a term that levels both feet** makes it stand at +4.4 cm (F233).
- Joints stopped at their range ends, and the error they leave, read directly as **"what this body is short of"** (Ryuki's stance: ordinary ranges fall, performer's ranges stand).
- For video, **starting from the previous frame's answer** takes a frame from 3–4 s to 0.7 s. Even for a person standing still, landmark jitter flips the verdict (4 of 40 frames "fall"), so **landmarks must be smoothed over neighbouring frames**.

## The tool's shape

The app is a Godot 4.8 front end connected to a Python physics core by JSON-RPC over WebSocket (the core runs as a child process). This time I added `pose.from_image` (photo) and `pose.from_video` (video) to the contract between them.

```
photo / video
  └─ MediaPipe Pose Landmarker (Tasks API) … 33 3D landmarks + visibility
       └─ align the body frame (remove the person's yaw; camera assumed level)
            └─ least squares on limb directions (inside joint ranges, scipy least_squares)
                 └─ can it stand (CoM vs support hull) / can it hold (joint torque / limit)
```

The MediaPipe part (producing 33 points) and the fitting part (33 points → angles) are kept separate, so that on a phone MediaPipe can run in the app and send only the 33 points to the core.

## What I did 1: turning 33 points into joint angles

### Match directions, not positions

The person in the photo and the figure have different limb proportions. Fitting the figure's joints to the 33 **positions** would hide the length difference in joint angles and bend elbows and knees oddly. So the fit looks for angles that make **each limb's direction** (unit vectors shoulder → elbow, elbow → wrist, hip → knee, …) match the photo.

Four kinds of residuals:

| Term | Content | Weight |
|---|---|---|
| Direction | each limb's direction difference (figure − photo); limbs with visibility < 0.5 are dropped | 1.0 |
| Floor (added for F233) | if both feet are planted in the photo, the height difference between the figure's ankles and toes | 30 /m |
| Chain | keep consecutive joints (spine, neck) similar | 0.5 |
| To rest | a weak pull towards the rest pose; it decides rotations the points can't see, such as forearm twist | 0.05 /rad |

- Angles are solved **with the joint ranges as bounds** (scipy `least_squares` with bounds). A pose outside the range ends at the range end, and the fit returns the joints at their limits (`at_limit`) and the per-limb error left over.
- Three initial guesses (current angles, rest pose, etc.); the lowest residual wins.
- The figure's pelvis stays upright (the check ignores pelvis orientation, side story 16's F221); the photo's trunk lean goes to the spine and hips.

### Building the tests without photos

At first I wanted a round-trip test of "draw the figure → MediaPipe → fit". But **MediaPipe found no person at all in images of the box mannequin** (F232, zero people in three images). It was trained on photos of people; a box doll doesn't look like one.

So I **synthesise 33 points in MediaPipe's format from the figure's joint positions** (`landmarks_from_rig`) and check that fitting them gives back the original angles. No copyright problem with photos, and the right answer is known.

| Test | Result |
|---|---|
| Random poses within 60% of the ranges → 33 points → fit | limb direction RMS error 0.12–0.16°, hand/foot/head position error under 8 cm |
| Person in the photo rotated 34° | the rotation goes into yaw; pose error under 1° |
| Hidden elbow (visibility < 0.5) | that arm keeps its current angles |
| Mixamo-style bone names | same (matched by humanoid names) |
| Right knee raised (Godot-side test) | knee comes back at 70°; standing on one foot without tilting gives "falls" |

The position error (under 8 cm) comes from rotations **the points can't see**, such as forearm twist, which the weak "to rest" term decides.

### Fitting Ryuki's stance from synthetic points

From side story 16's Ryuki stance (performer's ranges, 1.1 m between the ankles) I made 33 points and fitted them to a figure with **ordinary ranges** and one with **performer's ranges**.

![Synthetic 33 points (left) fitted to the ordinary-range figure (middle) and the performer-range figure (right)](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/images/ambac/app_photo_fit_en.png)

| Target ranges | Limb direction error (RMS) | Joints stopped at a range end | Verdict |
|---|---|---|---|
| Ordinary (hip abduction 45°, ankle inversion 25°) | 3.35° | both hip abductions | **falls** (margin −0.4 cm) |
| Performer (hip abduction 60°, ankle inversion 40°) | 0.17° | none | **stands** (margin +5.1 cm) |

Fitting the same points, a figure whose ranges are too small stops at the range ends, its feet end up in the wrong place, and it falls. Put the other way: **do the photo's pose with your own body (figure), and it tells you which joints are short and by how much**. The same answer I worked out by hand in side story 16 (an ordinary body lacks hip abduction) came out automatically.

## What I did 2: a real photo

I tried the test image that MediaPipe's distribution hosts (yoga Warrior II, both feet planted). **Its usage terms are unknown, so neither the image nor any screen made from it is in the repository or this article.**

The first try had **only one foot touching the floor and said "falls" (margin −73 cm)** (F233). Matching only limb directions, the different leg proportions and ranges of the person and the figure left the feet at different heights; the hip abduction stopped at its range end and the back foot lifted.

If both soles are on the floor in the photo (the lower of heel and toe within 5 cm), I added a term that levels the figure's ankles and toes:

| | First try (directions only) | With the floor term |
|---|---|---|
| Feet touching the floor | one | both |
| Verdict | falls (−73 cm) | **stands (+4.4 cm)** |
| Arm/trunk direction error | – | 0.1–0.7° |
| Leg direction error | – | 5–7° (hip abduction at its 45° end) |

The 5–7° leg error is F235. Warrior II's legs open about 50°, wider than the ordinary range (45°): the same thing as Ryuki's F227, now on a real photo. With the performer's range (60°) the leg error drops to 0.9–1.5°.

**Head orientation** remains weak (F234). The person faces almost straight to the side, but the figure's head turns only about 20°. From one photo, the depth of the nose and ears is the network's guess, and it gets less certain the more the face turns. I corrected only the head's tendency to tilt down (the nose sits below the ears even with the head level) by 15°; turning sideways is left to manual correction.

One photo takes 3–4 s (CPU only).

## What I did 3: frame by frame from a video

I made the single-photo processing run over the frames of a video:

- read the video at 10 frames per second (PyAV); MediaPipe runs in its video mode (tracking from the previous frame) to give the 33 points
- fit and check "can it stand" frame by frame; the app's playback bar moves between frames
- long videos are cut at 15 s

### 3–4 s per frame is too slow (F240)

Running the single-photo method (three initial guesses) per frame took 3–4 s a frame: over 5 minutes for a 10 s video (100 frames). **Solving once, starting from the previous frame's answer** brings it to 0.7 s (three guesses again after a frame with no person found). MediaPipe's reading adds 0.3 s, about 1 s in all. A side benefit: choosing the solution near the previous frame stops elbows and knees from flipping between two solutions.

### A person standing still, but the verdict wobbled (F239)

On a video of a person standing still (4 s made by slowly moving a photo, 40 frames), the per-frame verdict flickered between "stands" and "falls": **4 of 40 frames "fall"**, margin +3.2 ± 2.1 cm.

MediaPipe's points jitter from frame to frame even for the same pose (8.2 mm per frame on average). For a pose with only a few cm of margin, like both feet planted, that alone flips the verdict. So I **smooth the points over neighbouring frames** before fitting (an average weighted by visibility and a triangle). Sweeping the window:

| Smoothing window (each side) | Frames that "fall" | Margin jitter |
|---|---|---|
| none | 4 / 40 | ±2.1 cm |
| 0.2 s | 2 / 40 | ±1.4 cm |
| **0.4 s** | **0 / 40** | **±0.4 cm** |
| 0.8 s | 0 / 40 | ±0.3 cm |

After smoothing, joint angle jitter is 0.28° per frame. But too much smoothing shaves the peaks off real motion. On synthetic points (an arm raised slowly by 60°, 1 cm of noise on the points), smoothing reduced angle jitter to under 70% and kept the raised angle within 6°. The default is 0.3 s (3 frames each side at 10 fps), to be reduced for fast motion.

The movie at the top of this article is an example of this playback. I can't show a real video, so it plays a stream of points made from the figure (rest → Ryuki's stance, ordinary ranges).

## Aside: packaging it to run on Windows for testing

So that I can try it on my own Windows PC, the physics core was frozen with PyInstaller and bundled with the Godot export to run without Python (GitHub Actions' Windows runner goes from a photo to a verdict headless; it is not distributed yet and will be announced once verified). Three more failures here (F236–F238). The frozen core came to 690 MB because MediaPipe drags in OpenCV and matplotlib for drawing parts it doesn't use; removing them brought it to 338 MB (446 MB with video reading added, measured on Linux).

## Everything that went wrong

| F | What | Why | Lesson |
|---|---|---|---|
| F231 | In MediaPipe 1.4 the old API (`mp.solutions.pose`) is gone, and the new Tasks API stopped on a headless Linux without `libEGL.so.1` | 1.x removed `solutions`; the Tasks API loads GPU libraries even on CPU | Use the Tasks API; install `libegl1 libgles2` on Linux; return the reason when unavailable |
| F232 | MediaPipe found no person in images of the box mannequin | It is trained on photos of people | Build the round-trip test from synthetic 33 points made from the figure (the answer is known) |
| F233 | With both feet planted in the photo, one foot lifted and it "fell" (−73 cm) | Directions alone can't level both feet given different proportions and ranges | If both feet are planted in the photo, add a levelling term (+4.4 cm) |
| F234 | The face is turned almost sideways, but the head turns only about 20° | From one photo the depth of face points is uncertain | Fixed only the downward tilt; sideways turn left to manual correction; video or two views should help |
| F235 | Hip abduction stopped at its range end; legs off by 5–7° | The photo's pose is wider than ordinary ranges (same as Ryuki's F227) | Show the joints at their ends; that is itself the "shortfall" answer |
| F236 | The export read an old .pck next to the Godot binary and "exported" that | Godot reads a same-named .pck next to itself first | Keep the Godot binaries for export and for testing in separate places |
| F237 | The frozen physics core was 690 MB | MediaPipe drags in OpenCV and matplotlib | Exclude them and put empty stand-ins at the entry point (338 MB) |
| F238 | With the stand-in modules, it crashed right after start | Registering the parent first makes the child's `find_spec` raise ValueError | Check only the parent's name; if missing, register parent and child together |
| F239 | On a still person's video, the verdict flickered (4/40 frames "fall") | Points jitter 8 mm per frame; a borderline pose shows it in the verdict | Smooth points over neighbouring frames (0/40 with 0.4 s) |
| F240 | Video took 3–4 s per frame | Every frame was solved from scratch | Start from the previous frame's answer (0.7 s) |
| F241 | The screen was saved before the video results arrived | The save trigger didn't wait for the video processing to finish | Save after the video processing ends |

The most useful one, I think, is **F232**. Losing the most natural test ("draw the figure, read it, see if it comes back") forced **a test on synthetic 33 points with a known right answer**. Tests that use photos are awkward for both copyright and reproducibility, so it ended up being the better test.

## About the errors

- **Limits of one photo**: depth along the camera axis (the network's guess), hidden limbs, forearm twist (invisible in the points) and sideways face turns can't be read. Manual correction assumed.
- **Camera assumed level**: photos from above or below bias the trunk lean.
- **Body proportions and ranges**: the figure uses de Leva (1996) averages and typical ranges, not the person in the photo. That difference is exactly what makes the "shortfall" visible, but it is not a verdict on that person.
- **Check**: still poses in sequence. Even for video, momentum (briefly leaving the support during fast motion) is not modelled.
- **Smoothing**: the window was chosen from one still-person video and synthetic points. **Not yet tried on a video of a person actually moving.**

## Where things stand: photos became an input

The app's input is no longer only "a person turns joints"; it is now **photos and videos**. Numbers like side story 16's hand-read "1.1 m between the ankles" come automatically from the 33 points, get fitted onto the figure inside its ranges, and the joints that hit their ends are reported.

For a series that assumed it would only compute from a command line, **copying a pose from still images and checking the motion inside an app** was a big change of direction. Seeing the centre of mass turns vague form problems into clear ones. It might even serve medical uses, such as range-of-motion shortfalls in rehabilitation or checking postures prone to falls, but only **after checking against measurements of real people**.

## Next

- Try **videos of people actually moving**, and set the smoothing window by how fast they move.
- Use **two photos from different directions** to recover depth and face orientation (F234).
- A **check with momentum**: a controller that keeps the body balanced under gravity (F216).
- **Accuracy**: compare with motion capture, other tools (such as OpenSim) and measurements of real people.
- **Phones**: run MediaPipe in the app and send only the 33 points to the physics core.

## References and sources

- MediaPipe Pose Landmarker (Google, Apache-2.0): https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, M. Grundmann, "BlazePose: On-device Real-time Body Pose tracking," arXiv:2006.10204, 2020.
- P. de Leva, "Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters," *J. Biomech.*, 29(9), 1223–1230, 1996.
- Godot Engine 4.8 (MIT), PyAV (BSD), SciPy (BSD, `least_squares`), PyInstaller.
- Side story 16 (Ryuki's stance, Kiva's leg raise): article [14](DEVTO_URL_14) of this series, docs/39 in the repository.
- Code: https://github.com/okamasaya/simulation_AMBAC (`apps/ambac-app/`; the photo/video part of the physics core will be published along with the toolkit's release).
