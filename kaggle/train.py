import csv
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Student / split configuration (matches config/FA23-BCS-132.json and split.py)
STUDENT_ID = "FA23-BCS-132"
SPLIT_SEED = 1941833258
TRAIN_FRAC = 0.7
TEST_FRAC = 0.2

FIRST_RUN_EPOCHS = 10
RETRAIN_EPOCHS = 5
REPLAY_COUNT = 30000
BATCH_SIZE = 128
NUM_WORKERS = 4


def split_dataset(seed, food_dir, tr=0.70, te=0.20):
    """Exact stratified deterministic split matching split.py."""
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]
        test += ids[a:b]
        reserved += ids[b:]
    return sorted(classes), train, test


def find_food101_dir():
    input_root = Path("/kaggle/input")
    for meta_file in input_root.rglob("classes.txt"):
        if meta_file.parent.name == "meta":
            candidate = meta_file.parent.parent
            if (candidate / "images").is_dir():
                return candidate
    raise FileNotFoundError("Could not locate Food-101 directory with meta/classes.txt and images/")


def find_checkpoint():
    input_root = Path("/kaggle/input")
    for p in input_root.rglob("model.pt"):
        return p
    return None


def find_batch_csv():
    input_root = Path("/kaggle/input")
    for marker in input_root.rglob("current_batch.txt"):
        batch_filename = marker.read_text(encoding="utf-8").strip()
        if batch_filename and batch_filename.lower() != "none":
            csv_path = marker.parent / batch_filename
            if csv_path.is_file():
                return csv_path
    # Fallback: look for any CSV outside food-101
    for p in sorted(input_root.rglob("*.csv")):
        if "food-101" not in str(p):
            return p
    return None


class FoodDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        return self.transform(img), label


def build_transforms():
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))
    return correct / max(total, 1)


def main():
    gpu_count = torch.cuda.device_count()
    print(f"GPU count: {gpu_count}", flush=True)
    for idx in range(gpu_count):
        print(f"GPU {idx}: {torch.cuda.get_device_name(idx)}", flush=True)
    if gpu_count < 1:
        raise RuntimeError("CUDA GPU is required for training.")

    device = torch.device("cuda:0")
    food_dir = find_food101_dir()
    print(f"Food-101 dir: {food_dir}", flush=True)

    classes, train_ids, test_ids = split_dataset(SPLIT_SEED, food_dir, TRAIN_FRAC, TEST_FRAC)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    images_dir = food_dir / "images"

    train_samples = [
        (images_dir / f"{item}.jpg", class_to_idx[item.split("/")[0]])
        for item in train_ids
    ]
    test_samples = [
        (images_dir / f"{item}.jpg", class_to_idx[item.split("/")[0]])
        for item in test_ids
    ]
    print(f"Split loaded: train={len(train_samples)}, test={len(test_samples)}", flush=True)

    train_tf, eval_tf = build_transforms()
    ckpt_path = find_checkpoint()

    if ckpt_path is None:
        print("Mode: FIRST RUN (training from ImageNet-pretrained ResNet-50)", flush=True)
        trained_on_batch = "none"
        epochs = FIRST_RUN_EPOCHS
        lr = 3e-4
        selected_train = train_samples

        base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        base_model.fc = nn.Linear(base_model.fc.in_features, len(classes))
        first_train_gpus = gpu_count
        first_train_minutes = None
    else:
        print(f"Mode: RETRAIN (loading checkpoint from {ckpt_path})", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        classes = ckpt.get("classes", classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        first_train_gpus = int(ckpt["first_train_gpus"])
        first_train_minutes = float(ckpt["first_train_minutes"])

        batch_csv = find_batch_csv()
        if batch_csv is None:
            raise FileNotFoundError("Retrain triggered with checkpoint present, but no batch CSV found!")
        trained_on_batch = batch_csv.stem
        print(f"Loading new batch from {batch_csv} (trained_on_batch={trained_on_batch})", flush=True)

        batch_samples = []
        with open(batch_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = row["image_id"].strip().removesuffix(".jpg")
                label_name = row["label"].strip()
                if not img_id or not label_name:
                    continue
                if label_name not in class_to_idx:
                    raise ValueError(f"Unknown label '{label_name}' in batch CSV")
                batch_samples.append((images_dir / f"{img_id}.jpg", class_to_idx[label_name]))

        replay_samples = random.Random(int(time.time())).sample(
            train_samples, min(REPLAY_COUNT, len(train_samples))
        )
        selected_train = batch_samples + replay_samples
        print(
            f"Retrain samples: {len(batch_samples)} batch + {len(replay_samples)} replay = {len(selected_train)}",
            flush=True,
        )

        epochs = RETRAIN_EPOCHS
        lr = 5e-5
        base_model = models.resnet50(weights=None)
        base_model.fc = nn.Linear(base_model.fc.in_features, len(classes))
        base_model.load_state_dict(ckpt["state_dict"])

    base_model = base_model.to(device)
    model = nn.DataParallel(base_model) if gpu_count > 1 else base_model

    train_loader = DataLoader(
        FoodDataset(selected_train, train_tf),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    test_loader = DataLoader(
        FoodDataset(test_samples, eval_tf),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))

        scheduler.step()
        torch.cuda.synchronize()
        ep_sec = time.time() - ep_start
        train_acc = correct / max(total, 1)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={running_loss / total:.4f} | "
            f"train_acc={train_acc:.4f} | time={ep_sec:.1f}s",
            flush=True,
        )

    test_acc = evaluate(model, test_loader, device)
    total_minutes = round((time.time() - start_time) / 60.0, 2)
    print(f"Test top-1 accuracy: {test_acc:.4f} | run_minutes={total_minutes}", flush=True)

    if first_train_minutes is None:
        first_train_minutes = total_minutes

    out_dir = Path("/kaggle/working")
    state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(
        {
            "arch": "resnet50",
            "classes": classes,
            "state_dict": {k: v.cpu() for k, v in state_dict.items()},
            "first_train_gpus": first_train_gpus,
            "first_train_minutes": first_train_minutes,
        },
        out_dir / "model.pt",
    )

    metrics = {
        "accuracy": round(float(test_acc), 4),
        "model_version": "build-1",
        "trained_on_batch": trained_on_batch,
        "gpus": int(first_train_gpus),
        "train_minutes": float(first_train_minutes),
        "student_id": STUDENT_ID,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model.pt and metrics.json: {json.dumps(metrics)}", flush=True)


if __name__ == "__main__":
    main()
