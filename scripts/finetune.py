"""Fine-tune YOLO26 on your own labelled images, e.g. to add auto-rickshaws.

  python scripts/finetune.py --data configs/dataset_example.yaml --device mps

The best model is copied to weights/vehicles_ft.pt. To use it, set model.weights and model.classes in your config.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset YAML, see configs/dataset_example.yaml")
    ap.add_argument("--weights", default=str(ROOT / "weights/yolo26m.pt"), help="model to start from")
    ap.add_argument("--epochs", type=int, default=50, help="how many times to go through all training images")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8, help="images per step; lower it if memory runs out")
    ap.add_argument("--device", default="0", help="0 = NVIDIA GPU, mps = Apple GPU, cpu")
    ap.add_argument("--out", default=str(ROOT / "weights/vehicles_ft.pt"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists, choose another name with --out")

    model = YOLO(args.weights)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                project=str(ROOT / "runs/finetune"))
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model.trainer.best, out)
    print(f"best model -> {out}\ntraining charts -> {model.trainer.save_dir}")
