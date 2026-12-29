# Implementation Guide: how this project works, step by step

This guide explains the whole project in simple language. You only need basic Python to follow it.

1. [What the project does](#1-what-the-project-does)
2. [The big picture](#2-the-big-picture)
3. [Step by step: the life of one frame](#3-step-by-step-the-life-of-one-frame)
4. [What each file does](#4-what-each-file-does)
5. [Run it yourself](#5-run-it-yourself)
6. [Changes made to the first version](#6-changes-made-to-the-first-version)
7. [How accurate is it?](#7-how-accurate-is-it)
8. [Next step: teach it auto-rickshaws](#8-next-step-teach-it-auto-rickshaws)
9. [Word list](#9-word-list)
10. [Check your understanding](#10-check-your-understanding)

---

## 1. What the project does

You give it a traffic video or a live camera. You draw an imaginary line across the road. The program counts
every vehicle that crosses the line, and records **what it was** (car, motorcycle, bus or truck) and **which
way it went**.

Imagine a person sitting beside the road with a notebook, making a mark for each vehicle that passes a pole.
This program does that job.

It does **not** read number plates.

## 2. The big picture

A video is a stack of photos, called **frames**, shown quickly (often 25–30 per second). The program handles
one frame at a time:

```
 frame ──► 1. DETECT ──► 2. TRACK ──► 3. COUNT ──► 4. SAVE / DRAW
           "What is      "Is this     "Did it      video, CSV,
            here?"        the same     cross the    JSON summary
                          car as       line?"
                          before?"
```

**Why isn't detection enough?** The detector has no memory. If a car is visible for 60 frames, it reports "a
car" 60 times. Tracking gives the car a number, such as #7, so we know it is one car and count it once.

## 3. Step by step: the life of one frame

### Step 1: Detect (YOLO26)

**YOLO26** is a neural network that has already learned from a large public photo collection called **COCO**.
For each vehicle, it returns:

- a **box** around it
- a **class**, such as `car`
- a **confidence** from 0 to 1, meaning how sure it is

We keep even weak detections (`conf: 0.1`), because the next step can use them.

### Step 2: Track (ByteTrack)

**ByteTrack** links boxes between frames:

1. It predicts where each known vehicle should be now, based on its movement.
2. It matches the **strong** detections to those predictions by checking how much the boxes overlap.
3. It then tries the **weak** detections on the vehicles still unmatched. A half-hidden car often gets a low
   score, and this second round stops us from losing it.
4. A strong detection with no match becomes a new vehicle with a new ID.

If a vehicle disappears, its ID is kept for about 30 frames (`track_buffer`) in case it comes back.

### Step 3: Count (our own logic)

This is the heart of the project: `vehicle_counter/line_counter.py`.

**a) Turn the box into one point.** A box is large, so "when did it cross?" is unclear. We use one point in
the middle of the lower half of the box, which stays steady on the vehicle's body.

**b) Ask which side of the line the point is on.** A formula gives the distance from the line with a sign:
minus on one side, plus on the other.

| Frame | Distance from line | Side |
|---|---|---|
| 10 | -40 | above |
| 11 | -15 | above |
| 12 | +12 | below → **crossed!** |

When the sign changes, the vehicle has crossed. Minus to plus is one direction (`in`), and plus to minus is
the other (`out`).

**c) Avoid wrong counts.** Real video is messy, so there are safety rules:

| Problem | Rule |
|---|---|
| The box shakes while the car stands on the line | **Dead zone:** ignore the point while it is within 4 pixels of the line |
| A car passes beside the end of the line | **Finite line:** the path must cut the part that is drawn |
| A car crosses, reverses and crosses again | **Count once:** one count per vehicle per line |
| A car looks like a truck for one frame | **Voting:** use the class with the most confidence over all frames so far |
| Memory fills up on a camera that runs for days | **Forget:** drop vehicles not seen for 90 frames |

### Step 4: Save and draw

- **CSV:** one row per crossing (time, vehicle ID, line, direction, class). Opens in Excel.
- **JSON summary:** the final totals.
- **Video** (optional): the original with lines, boxes and counts drawn on it.

## 4. What each file does

Reading them in this order works well:

| Order | File | Job |
|---|---|---|
| 1 | `configs/default.yaml` | All settings: model, line position, counting rules |
| 2 | `run.py` | The manager: reads frames, calls each step, saves results |
| 3 | `vehicle_counter/tracker.py` | Steps 1 and 2: runs YOLO26 and ByteTrack |
| 4 | `vehicle_counter/line_counter.py` | Step 3: the counting logic |
| 5 | `vehicle_counter/annotate.py` | Step 4: drawing |
| 6 | `vehicle_counter/config.py` | Reads and checks the settings |
| 7 | `configs/bytetrack.yaml` | Tracker settings |

Supporting files:

| File | Job |
|---|---|
| `scripts/download_weights.py` | Downloads the trained model |
| `scripts/evaluate_counts.py` | Compares the program's counts with yours |
| `scripts/finetune.py`, `configs/dataset_example.yaml` | Train on your own images |
| `export_trt.py` | Converts the model to a faster format for NVIDIA GPUs |
| `tests/` | 50 small automatic checks |
| `.github/workflows/tests.yml` | Runs those checks on GitHub after each push |
| `Dockerfile`, `docker-compose.yml` | Package everything to run the same way on another machine |

## 5. Run it yourself

These commands are for an Apple Silicon Mac. On an NVIDIA machine, leave out `--device mps`.

```bash
# 1. one-time setup (needs Python 3.10 or newer)
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
python scripts/download_weights.py

# 2. check that everything works
python -m pytest

# 3. put a video in input/ and count
python run.py --source input/traffic.mp4 --output runs/traffic.mp4 --device mps
```

`mps` means "use the Mac's built-in GPU". On an M4 it ran at about 21 frames per second, compared with one
frame every 9 seconds or so on the CPU.

**Placing the line.** Positions go from 0 to 1. `0,0` is the top-left corner and `1,1` is the bottom-right.
This draws a line across the frame, 60% of the way down:

```bash
python run.py --source input/traffic.mp4 --device mps --output runs/traffic.mp4 \
  --line "gate:0.1,0.6,0.9,0.6:down,up"
```

## 6. Changes made to the first version

### Bugs fixed (all in live camera mode)

**1. It gave up after one failed reconnect**
- *Before:* if the camera was still off at the first retry, the program quit without saving the summary.
- *Now:* it tries 5 times and waits longer each time (1, 2, 4, 8, 16 seconds). If the camera never returns, it
  still saves the summary. After a successful reconnect, it has all 5 tries again.
- *Where:* the main loop in `run.py`.

**2. It missed vehicles after a reconnect**
- *Before:* the tracker started numbering from #1 again, but the counter remembered "#1 is already counted".
  In a test with 3 cars, it counted 1.
- *Now:* the counter forgets old IDs but keeps the totals. The same test counts 3.
- *Where:* `reset_tracks()` in `vehicle_counter/line_counter.py`.

**3. It showed the camera password**
- *Before:* the full address, such as `rtsp://admin:password@camera`, was saved in the summary and could
  appear on screen.
- *Now:* it is written as `rtsp://***@camera`.
- *Where:* `redact()` and `try_open()` in `run.py`.

**4. Restarting erased old results**
- *Before:* each start wrote over the same file.
- *Now:* live runs add the start time to the name, such as `events-20261230-101500.csv`.
- *Where:* `output_paths()` in `run.py`.

**5. A video file opened from a web link was treated as a live camera**
- *Before:* when the video ended, the program "reconnected" and played it again, which could count it twice.
- *Now:* a web video with a known length is treated as a normal file.
- *Where:* `is_live()` in `run.py`.

### Things added

| Added | Why |
|---|---|
| 16 new tests (34 → 50) | So these bugs cannot return unnoticed |
| `scripts/evaluate_counts.py` | To measure whether the counts are right |
| `scripts/finetune.py` and a dataset template | To add new vehicle types later |
| Automatic tests on GitHub | Each push is checked for you |
| `LICENSE` (AGPL-3.0) | Tells others how they may use the code; same licence as Ultralytics |
| README updates | Correct clone link, Mac instructions, settings explained, accuracy, limits |
| This guide | To understand the project |

## 7. How accurate is it?

Speed tells you how fast the program is, not whether it is right. To check that, we compare it with a count
made without the AI.

| | Real | Program |
|---|---|---|
| Left road, coming down | 7 | 7 |
| Right road, going up | 3 | 3 |
| **Total** | **10** | **10** |

**Be careful with this result.** It is one 21-second motorway clip with light traffic and good light. It shows
that the counter works. It does not show how well it handles a crowded Indian road.

**Do this next with your own video:**

1. Record 1–2 minutes of traffic from a bridge or a high window.
2. Run the program on it.
3. Watch the original video and count by hand. Do it twice to be sure.
4. Compare, using your own numbers:
   ```bash
   python scripts/evaluate_counts.py runs/traffic.summary.json --truth L1.down=24 L1.up=19
   ```
5. For each mistake, find the reason. Was the vehicle not detected? Did its ID change? Was the line in a bad
   place?

## 8. Next step: teach it auto-rickshaws

The model has never been taught what an auto-rickshaw is, so it will miss them or call them something else.
Teaching an already trained model something new is called **fine-tuning**. It is like teaching a driver to ride
a scooter: they already know the road, so they learn quickly.

The training script is ready, and was tested on a tiny sample dataset. **The real training has not been done**,
because it needs labelled photos:

1. **Collect** photos of Indian traffic. A few hundred is a reasonable start; vary the place, time and angle.
2. **Label** them by drawing a box around *every* vehicle, not only the auto-rickshaws. Free tools such as
   CVAT or Label Studio can export in "YOLO" format.
3. **Split** them: about 80% for training (`train`) and 20% for the exam (`val`). Never put the same photo, or
   near-identical frames of one video, in both.
4. **Describe** the dataset in a copy of `configs/dataset_example.yaml`.
5. **Train:**
   ```bash
   python scripts/finetune.py --data configs/my_dataset.yaml --device mps
   ```
6. **Use it:** in your config, set `weights: weights/vehicles_ft.pt` and add `auto-rickshaw` to `classes`.
7. **Measure again** as in section 7, and compare with the old model on the same video.

## 9. Word list

| Word | Meaning |
|---|---|
| **Frame** | One photo from a video |
| **FPS** | Frames per second |
| **Model / weights** | The trained network / the file that stores what it learned |
| **Bounding box** | The rectangle around an object |
| **Class** | The type of object, such as car or bus |
| **Confidence** | How sure the model is, from 0 to 1 |
| **IoU** | How much two boxes overlap: 0 = not at all, 1 = exactly the same |
| **Track ID** | The number given to one vehicle while it is visible |
| **ID switch** | A mistake where one vehicle gets a new number |
| **Occlusion** | One object hiding another |
| **COCO** | The public photo collection the model learned from |
| **Fine-tuning** | Further training on your own data |
| **RTSP** | A common way for security cameras to send live video |
| **CUDA / MPS** | Ways to use an NVIDIA GPU / an Apple GPU |

## 10. Check your understanding

Try to answer before opening each one.

<details><summary>Why do we need tracking as well as detection?</summary>
The detector has no memory. Without IDs, the same car would look like a new car in every frame.
</details>

<details><summary>Why keep detections with a confidence of only 0.1?</summary>
ByteTrack uses weak detections in its second round to hold on to half-hidden vehicles. New vehicles still need a
stronger score.
</details>

<details><summary>What would happen without the dead zone?</summary>
A shaking box could change sides many times and look like many crossings. "Count once" would limit the damage, but
the car could be counted before it really crossed, or in the wrong direction.
</details>

<details><summary>Why does the counter forget IDs after a reconnect?</summary>
The tracker starts again from #1. The new #1 is a different car, so the old memory would be wrong.
</details>

<details><summary>We got 10 out of 10. Can we say the project is 100% accurate?</summary>
No. It was one short, easy clip. We need longer and harder videos before making a claim like that.
</details>
