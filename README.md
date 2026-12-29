# Vehicle Detection, Tracking & Counting

Real-time vehicle counting from video files, RTSP/HTTP streams or webcams.
**YOLO26-M** detects vehicles, **ByteTrack** gives each one a persistent ID, and a line-crossing counter
counts every vehicle **by class and by direction** when it crosses one or more user-defined lines.

New to computer vision? Start with the [step-by-step guide](docs/IMPLEMENTATION_GUIDE.md).

![demo](docs/demo.jpg)

*Two counting lines, one per carriageway. A vehicle gets a box only at the moment its counting point
crosses a line; the line flashes and the per-class panel (top-left) updates.*

## Features

- YOLO26-M detection (COCO-pretrained by default: `car`, `motorcycle`, `bus`, `truck`), with a drop-in
  path for a fine-tuned model or a TensorRT engine
- ByteTrack multi-object tracking (Ultralytics' built-in implementation, tuned config in `configs/bytetrack.yaml`)
- Any number of counting lines, each with its own direction names (e.g. `northbound` / `southbound`)
- Robust counting: jitter dead zone, finite line segments, one count per vehicle per line,
  majority-vote vehicle class
- Outputs: annotated video, a CSV with one row per crossing, and a JSON summary
- Live-stream friendly: auto-reconnect, camera passwords kept out of logs and results, clean shutdown on Ctrl-C / `docker stop`
- Docker image with GPU support and a `docker compose` service

## How it works

```
frame ──► YOLO26-M ──► ByteTrack ──► LineCrossingCounter ──► events CSV / summary JSON
          (boxes,      (track IDs)    (per-line, per-direction,       │
           classes)                    per-class counts)              └─► annotated video
```

**Counting point.** Each vehicle is represented by the centre of the **lower half** of its bounding box
(horizontally centred, 75% of the way down the box). It stays on the vehicle body, so it is steadier than
the bottom edge, which jumps with shadows, wheels and partial occlusion. Other options: `bottom_center`,
`center`, `top_center`.

**Direction.** Each line goes from `start` to `end`. Looking from `start` towards `end`, a vehicle crossing
from the left side to the right side is counted as `in`, and the opposite as `out`.
For a horizontal line drawn left → right, `in` = moving **down** the frame and `out` = moving **up**.
The green arrow drawn on each line points to its `in` side. Both names can be changed per line.

**Robustness rules** (`vehicle_counter/line_counter.py`):

| Rule | Why |
|---|---|
| **Dead zone:** the side of a line is only updated when the point is more than `dead_zone` px away from it | a vehicle wobbling on the line cannot be counted twice |
| **Finite segment:** the movement must pass through the drawn segment, not its infinite extension | vehicles in lanes beside a short line are ignored |
| **Count once:** a track is counted at most once per line (`count_once`) | stops U-turns and ID noise from adding extra counts |
| **Class vote:** class = confidence-weighted majority over the track's whole history | a car briefly detected as a truck at the line is still counted as a car |
| **Stale tracks:** state for tracks unseen for `max_track_age` frames is dropped | memory stays bounded on long-running streams |

## Project structure

```
vehicle-detection-counting-indian-vehicles/
├── run.py                      # CLI entry point: video/stream → counts, video, CSV, JSON
├── export_trt.py               # export weights to a TensorRT engine
├── scripts/
│   ├── download_weights.py     # fetch official YOLO26 weights into weights/
│   ├── evaluate_counts.py      # compare the program's counts with a hand count
│   └── finetune.py             # train on your own labelled images
├── vehicle_counter/
│   ├── tracker.py              # YOLO26 + ByteTrack wrapper
│   ├── line_counter.py         # line-crossing logic (pure numpy, no model dependency)
│   ├── config.py               # YAML config loading, line parsing
│   └── annotate.py             # drawing: boxes, lines, count panel
├── configs/
│   ├── default.yaml            # model, counting and line settings
│   ├── bytetrack.yaml          # tracker settings
│   ├── example_two_carriageways.yaml
│   └── dataset_example.yaml    # template for fine-tuning data
├── tests/                      # pytest tests
├── .github/workflows/tests.yml # runs the tests on every push
├── docs/                       # demo image and step-by-step guide
├── weights/                    # model weights (not committed)
├── input/                      # videos to process (not committed)
├── runs/                       # outputs (not committed)
├── Dockerfile
├── docker-compose.yml
├── LICENSE
└── requirements.txt
```

## Setup

Requires Python 3.10+. The default settings expect an NVIDIA GPU with CUDA. On other machines, add `--device`:

| Machine | Option | Speed (model + tracking, one 720p image) |
|---|---|---|
| NVIDIA GPU | none needed | see [Performance](#performance) |
| Apple Silicon Mac | `--device mps` | about 21 FPS on an M4 |
| No GPU | `--device cpu` | very slow: about 0.1 FPS with YOLO26-M, 1.6 FPS with YOLO26-N (same M4) |

On a CPU, the small model helps (`python scripts/download_weights.py yolo26n.pt`, then
`--weights weights/yolo26n.pt`), but it misses more vehicles: 10 found instead of 19 in the demo image.

```bash
git clone https://github.com/yashjain-devsec/vehicle-detection-counting-indian-vehicles.git
cd vehicle-detection-counting-indian-vehicles
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # NVIDIA: pick the build for your CUDA
# on a Mac use this instead: pip install torch torchvision
pip install -r requirements.txt
python scripts/download_weights.py          # → weights/yolo26m.pt
python -m pytest                            # 50 tests
```

## Usage

```bash
# video file → annotated video + events CSV + summary JSON
python run.py --source input/traffic.mp4 --output runs/traffic.mp4 --h264

# use a line setup from a config file
python run.py --source input/traffic.mp4 --config configs/example_two_carriageways.yaml --output runs/out.mp4

# define a line on the command line: name:x1,y1,x2,y2[:in_label,out_label] (repeatable)
python run.py --source input/traffic.mp4 --line "gate:0.1,0.6,0.9,0.6:southbound,northbound" --output runs/out.mp4

# live RTSP stream, counts only (no video written), preview window
python run.py --source rtsp://user:pass@camera/stream --show

# webcam
python run.py --source 0 --show
```

| Option | Meaning |
|---|---|
| `--source` | video file, RTSP/RTMP/HTTP URL, or webcam index |
| `--config` | YAML config (default `configs/default.yaml`) |
| `--line` | counting line, repeatable; replaces the config's lines |
| `--output` | write the annotated video here |
| `--h264` | re-encode the video to H.264 with ffmpeg so it plays in browsers |
| `--events` | path of the events CSV (default: next to `--output`, else `runs/events.csv`) |
| `--draw-all` | box every tracked vehicle, not only vehicles crossing a line |
| `--show` | live preview window (needs a display; `q` quits) |
| `--weights`, `--device` | override the config's model weights / device |
| `--max-frames` | stop after N frames |
| `--reconnects` | reopen attempts in a row when a live stream drops (default 5); waits 1, 2, 4… s, up to 30 s |

### Outputs

For `--output runs/traffic.mp4`:

- `runs/traffic.mp4`: annotated video
- `runs/traffic.events.csv`: one row per crossing
  ```
  frame_idx,timestamp,track_id,line,direction,class_id,class_name
  26,0.8675,3,Left,away,2,car
  ```
  `timestamp` is seconds into the video for files, and Unix time for live streams.
- `runs/traffic.summary.json`: counts per line → direction → class, plus totals per direction

For live streams, the start time is added to every name (`traffic-20261230-101500.events.csv`), so a restart
never overwrites earlier results. Each file covers one run; add them up for a longer period.

## Configuration

`configs/default.yaml`; any key left out of your own config falls back to the defaults in
`vehicle_counter/config.py`.

```yaml
model:
  weights: weights/yolo26m.pt          # .pt or TensorRT .engine
  classes: [car, motorcycle, bus, truck]  # class names to keep; null = every model class
  conf: 0.1                            # keep ≤ track_low_thresh so ByteTrack's low-score stage gets boxes
  iou: 0.7
  imgsz: 640
  device: 0
  half: true                           # FP16 inference

tracker: configs/bytetrack.yaml

counting:
  anchor: lower_half_center            # lower_half_center | bottom_center | center | top_center
  dead_zone: 4                         # px
  count_once: true
  max_track_age: 90                    # frames
  line_coords: normalized              # normalized (0–1 of width/height) | pixels

lines:
  - name: L1
    start: [0.05, 0.6]
    end: [0.95, 0.6]
    labels: {in: down, out: up}
```

**What the model settings mean**

| Setting | In simple words |
|---|---|
| `conf` | how sure the model must be (0–1) before a detection is kept |
| `iou` | how much two boxes may overlap before they are treated as the same vehicle |
| `imgsz` | size the frame is shrunk to before detection; smaller is faster but misses small vehicles |
| `half` | use 16-bit instead of 32-bit numbers: faster, with almost no loss of accuracy |

**Placing lines:** put a line across the lanes where vehicles are large and clearly separated, usually
the lower-middle of the frame. Because the counting point is the centre of the lower half of the box, draw
the line where the middle of a vehicle's lower body passes, not where its wheels touch the road.
Use one line per carriageway if you want separate counts.

## Docker

Needs Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
docker compose build        # downloads YOLO26-M into the image if weights/ is empty

# process a file from ./input; results go to ./runs
SOURCE=/data/input/traffic.mp4 OUTPUT=runs/traffic.mp4 docker compose up

# with a different line config
SOURCE=/data/input/traffic.mp4 CONFIG=configs/example_two_carriageways.yaml OUTPUT=runs/traffic.mp4 docker compose up

# long-running stream service: counts only, restarts on failure
SOURCE=rtsp://user:pass@camera/stream OUTPUT= RESTART=unless-stopped docker compose up -d
docker compose logs -f      # crossing events are printed live
docker compose stop         # finalizes the video and writes the summary before exiting
```

| Variable | Default | |
|---|---|---|
| `SOURCE` | `/data/input/video.mp4` | `./input` is mounted at `/data/input` |
| `CONFIG` | `configs/default.yaml` | `./configs` is mounted, so edits need no rebuild |
| `OUTPUT` | `runs/output.mp4` | empty = don't write a video |
| `RESTART` | `no` | `unless-stopped` for a stream service |

Without compose:

```bash
docker build -t vehicle-counter .
docker run --rm --gpus all -v "$PWD/input:/data/input:ro" -v "$PWD/runs:/app/runs" \
  vehicle-counter --source /data/input/traffic.mp4 --output runs/traffic.mp4 --h264

# run the unit tests inside the image
docker run --rm --entrypoint python vehicle-counter -m pytest -q -p no:cacheprovider
```

To use custom weights without rebuilding, uncomment the `./weights` volume in `docker-compose.yml`.

## Custom / fine-tuned model

To train one, label your images, describe them in a copy of `configs/dataset_example.yaml`, and run:

```bash
python scripts/finetune.py --data configs/my_dataset.yaml     # → weights/vehicles_ft.pt
```

To use it:

1. Put the model in `weights/`, e.g. `weights/vehicles_ft.pt`.
2. In your config, set `model.weights: weights/vehicles_ft.pt` and `model.classes` to the model's class
   names (or `null` for all of them).

Nothing else changes: class names come from the model itself.

## TensorRT

```bash
python export_trt.py --weights weights/yolo26m.pt --imgsz 640 --half   # → weights/yolo26m.engine
python run.py --source input/traffic.mp4 --weights weights/yolo26m.engine --output runs/out.mp4
```

An engine only works on the GPU model and TensorRT version it was built with, so build it on the target
machine. TensorRT is not included in the Docker image.

## Performance

Measured on an NVIDIA RTX 4070 with a 4K / 30 fps clip, YOLO26-M at `imgsz` 640, FP16:

- detection + tracking + counting: **~55 FPS**
- end-to-end with 4K decode, drawing and video writing: ~10 FPS. At 4K, video I/O is the bottleneck, not
  the model; with `OUTPUT=` (counts only) or lower-resolution streams, throughput approaches the model speed.

## Accuracy

| Clip | Conditions | Hand count | Program | Error |
|---|---|---|---|---|
| [Roboflow `vehicles.mp4`](https://media.roboflow.com/supervision/video-examples/vehicles.mp4), 21 s, 4K | motorway, daylight, light traffic | 10 | 10 | 0% |

This is one short, easy clip, so it shows the counter works but **not** how it performs in dense or Indian
traffic. To measure your own video, count the vehicles by hand and compare:

```bash
python run.py --source input/vehicles.mp4 --output runs/vehicles.mp4 \
  --line "Left:0.15,0.6,0.46,0.6:down,up" --line "Right:0.51,0.6,0.9,0.6:down,up"
python scripts/evaluate_counts.py runs/vehicles.summary.json --truth Left.down=7 Right.up=3
```

## Limitations

- The COCO model has no `auto-rickshaw` class, so on Indian roads they are missed or counted as another
  vehicle until you fine-tune.
- The COCO model has no `van` class: vans are usually detected as `truck` (sometimes `car`).
  Fine-tune on your own classes to fix this.
- Counts depend on the line placement. Very congested traffic or heavy occlusion at the line can cause
  ID switches; place lines where vehicles are well separated.
- One counting process handles one source. Run one container per camera.

## Tests

```bash
python -m pytest -q
```

They cover direction conventions, segment bounds, dead-zone jitter, count-once, fast vehicles that jump
the line in one frame, class voting, stream reconnects, password hiding, accuracy measurement, multiple lines and tracks, stale-track purging, config parsing,
tracker output parsing and drawing. No GPU or model weights are needed.

## License

[AGPL-3.0](LICENSE), the same license as [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO26,
ByteTrack), which this project uses. Check its terms before distributing or deploying this code.
