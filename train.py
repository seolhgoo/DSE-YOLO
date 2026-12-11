import argparse
import os
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train DSE-YOLO",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scale", choices=list("nsml"), default="n")
    parser.add_argument(
        "--dataset", default="visdrone", help="visdrone, aitod, or a dataset YAML path"
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--optimizer", choices=["auto", "SGD", "Adam", "AdamW"], default="auto"
    )
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    os.environ["PYTHONPATH"] = str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / "runs/.cache"))
    from ultralytics.models.yolo.detect import DetectionTrainer

    if args.resume:
        overrides = {
            "resume": str(args.resume.expanduser().resolve()),
            "device": args.device,
        }
    else:
        dataset = (
            root / "DSE/datasets" / f"{args.dataset}.yaml"
            if args.dataset in {"visdrone", "aitod"}
            else Path(args.dataset).expanduser()
        )
        overrides = {
            "task": "detect",
            "mode": "train",
            "model": str(root / "DSE/model" / f"DSE-YOLO-{args.scale}.yaml"),
            "data": str(dataset.resolve()),
            "device": args.device,
            "batch": args.batch,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "workers": args.workers,
            "seed": args.seed,
            "optimizer": args.optimizer,
            "patience": args.patience,
            "project": args.project,
            "name": args.name or f"DSE-YOLO-{args.scale}-{dataset.stem}",
            "pretrained": False,
            "deterministic": True,
            "amp": args.amp,
            "plots": args.plots,
            "close_mosaic": 10,
            "max_det": 300,
        }
    DetectionTrainer(overrides=overrides).train()


if __name__ == "__main__":
    main()
