"""End-to-end tests of run.py's main loop with a fake camera and a fake tracker (no model, no network)."""

import csv
import json

import numpy as np
import pytest

import run
from vehicle_counter.tracker import Tracks

URL = "rtsp://admin:SECRET@cam/stream"


class FakeTracker:
    """One car per connection. It crosses the default line (y = 288 of 480) on its third frame."""

    names = {2: "car"}

    def __init__(self, *args, **kwargs):
        self.frame = 0

    def reset(self):
        self.frame = 0  # like ByteTrack, the next car gets id 1 again

    def __call__(self, frame):
        y = [100, 200, 400, 450][min(self.frame, 3)]
        self.frame += 1
        return Tracks(np.array([1]), np.array([[300.0, y - 30, 340, y + 10]]), np.array([2]), np.array([0.9]))


@pytest.fixture
def camera(monkeypatch, tmp_path):
    """Returns run_with(connections): each entry is the frames served by one connection, None = refused."""
    def run_with(connections, *extra, source=URL, frame_count=0):
        remaining = list(connections)
        waits = []

        class FakeCapture:
            def __init__(self, *args):
                self.frames = remaining.pop(0) if remaining else None

            def isOpened(self):
                return self.frames is not None

            def get(self, prop):
                return {run.cv2.CAP_PROP_FRAME_WIDTH: 640, run.cv2.CAP_PROP_FRAME_HEIGHT: 480,
                        run.cv2.CAP_PROP_FPS: 30, run.cv2.CAP_PROP_FRAME_COUNT: frame_count}[prop]

            def read(self):
                if not self.frames:
                    return False, None
                self.frames -= 1
                return True, np.zeros((480, 640, 3), np.uint8)

            def release(self):
                pass

        monkeypatch.setattr(run.cv2, "VideoCapture", FakeCapture)
        monkeypatch.setattr(run, "VehicleTracker", FakeTracker)
        monkeypatch.setattr(run.time, "sleep", waits.append)
        monkeypatch.setattr("sys.argv", ["run.py", "--source", source, "--events", str(tmp_path / "cam.csv"), *extra])
        run.main()
        (summary,) = tmp_path.glob("*.summary.json")
        (events,) = tmp_path.glob("*.csv")
        with open(events) as f:
            rows = list(csv.DictReader(f))
        return json.loads(summary.read_text()), rows, waits

    return run_with


def test_every_car_counted_when_ids_restart_after_reconnect(camera):
    summary, rows, _ = camera([4, 4, 4], "--reconnects", "2")
    assert summary["totals"] == {"L1": {"down": 3, "up": 0}}
    assert len(rows) == 3


def test_failed_reconnects_are_retried(camera):
    summary, _, waits = camera([4, None, None, 4], "--reconnects", "3")
    assert summary["totals"]["L1"]["down"] == 2
    assert waits[:3] == [1, 2, 4]  # waits longer after each failure


def test_summary_written_when_camera_never_returns(camera):
    summary, _, waits = camera([4], "--reconnects", "3")
    assert summary["totals"]["L1"]["down"] == 1
    assert len(waits) == 3


def test_attempts_refill_after_successful_reconnect(camera):
    summary, _, _ = camera([4, 4, 4, 4], "--reconnects", "1")
    assert summary["totals"]["L1"]["down"] == 4


def test_password_not_in_logs_or_summary(camera, capsys):
    summary, _, _ = camera([4], "--reconnects", "1")
    assert summary["source"] == "rtsp://***@cam/stream"
    assert "SECRET" not in capsys.readouterr().out


def test_unreachable_camera_error_hides_password(camera):
    with pytest.raises(SystemExit) as e:
        camera([None])
    assert "SECRET" not in str(e.value) and "cam/stream" in str(e.value)


def test_http_video_file_is_not_replayed(camera):
    summary, _, waits = camera([4, 4], source="https://host/clip.mp4", frame_count=4)
    assert summary["totals"]["L1"]["down"] == 1 and waits == []


@pytest.mark.parametrize("source, expected", [
    ("rtsp://user:p@ss/w@cam:554/s", "rtsp://***@cam:554/s"),
    ("http://cam/v?user=a&password=x_y&ch=1", "http://cam/v?user=a&password=***&ch=1"),
    ("rtsp://cam/stream", "rtsp://cam/stream"),
    ("input/me@home.mp4", "input/me@home.mp4"),
    ("0", "0"),
])
def test_redact(source, expected):
    assert run.redact(source) == expected


def test_output_paths(tmp_path):
    out = str(tmp_path / "a.mp4")
    names = [p.name for p in run.output_paths(out, None)]
    assert names == ["a.mp4", "a.events.csv", "a.summary.json"]
    names = [p.name for p in run.output_paths(out, None, "20260101-080000")]
    assert names == ["a-20260101-080000.mp4", "a-20260101-080000.events.csv", "a-20260101-080000.summary.json"]
    video, events, summary = run.output_paths(None, None, "S")
    assert (video, events.name, summary.name) == (None, "events-S.csv", "events-S.summary.json")
