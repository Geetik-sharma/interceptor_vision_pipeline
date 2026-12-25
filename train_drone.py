import random
import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw_kaggle"
OUT_DIR = ROOT_DIR / "data" / "drone_dataset"


def resolve_dataset_yaml(val_ratio: float = 0.15, seed: int = 42) -> Path:
    """
    Reuses existing train/valid folders if present in RAW_DIR; otherwise builds an
    85/15 train/val split in OUT_DIR and writes drone_data.yaml.
    """
    # Check if dataset already has pre-split train and valid/val folders
    train_dirs = [p for p in RAW_DIR.rglob("train") if p.is_dir()]
    val_dirs = [p for p in RAW_DIR.rglob("*") if p.is_dir() and p.name in {"valid", "val"}]

    yaml_path = OUT_DIR / "drone_data.yaml"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if train_dirs and val_dirs:
        train_img = train_dirs[0] / "images" if (train_dirs[0] / "images").exists() else train_dirs[0]
        val_img = val_dirs[0] / "images" if (val_dirs[0] / "images").exists() else val_dirs[0]

        test_dirs = [p for p in RAW_DIR.rglob("test") if p.is_dir()]
        test_line = ""
        if test_dirs:
            test_img = test_dirs[0] / "images" if (test_dirs[0] / "images").exists() else test_dirs[0]
            test_line = f"test: {test_img.as_posix()}\n"

        # TODO 1: Write drone_data.yaml pointing directly to the existing splits
        yaml_content = (
            f"train: {train_img.as_posix()}\n"
            f"val: {val_img.as_posix()}\n"
            f"{test_line}"
            "names:\n"
            "  0: drone\n"
        )
        yaml_path.write_text(yaml_content, encoding="utf-8")
        return yaml_path
    # Fallback: split flat folder into OUT_DIR/train and OUT_DIR/val
    images = sorted([p for p in RAW_DIR.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not images:
        raise FileNotFoundError(f"No images found under {RAW_DIR}")

    random.seed(seed)
    random.shuffle(images)
    split_idx = int(len(images) * (1.0 - val_ratio))
    splits = {"train": images[:split_idx], "val": images[split_idx:]}

    for split_name, img_list in splits.items():
        img_out = OUT_DIR / split_name / "images"
        lbl_out = OUT_DIR / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in img_list:
            # TODO 2: Copy img_path to (img_out / img_path.name) and copy matching .txt label
            #         (if it exists—remember ~10% negative background images have empty/no labels).
            pass

    # Write yaml_path pointing to OUT_DIR/train/images and OUT_DIR/val/images
    return yaml_path

def train_model(yaml_path: Path) -> None:
    model = YOLO(str(ROOT_DIR / "weights" / "yolo11n.pt"))

    model.train(
        data=str(yaml_path),
        epochs=40,
        patience=15,         # Early stopping if validation mAP plateaus
        imgsz=640,
        batch=24,            # Comfortably fits 6 GB VRAM with FP16 AMP (or use batch=0.75)
        device=0,
        workers=2,           # Safe multiprocessing worker count on Windows
        cache=False,         # Streams from SSD without filling 16 GB system RAM
        single_cls=True,     # Maps all labels into class 0 ('drone')
        degrees=15.0,        # Augments banked/pitched quadcopter silhouettes
        close_mosaic=8,      # Disables mosaic in final 8 epochs for tight box regression
        project=str(ROOT_DIR / "runs"),
        name="drone_yolo11n",
    )

if __name__ == "__main__":
    dataset_yaml = resolve_dataset_yaml()
    train_model(dataset_yaml)