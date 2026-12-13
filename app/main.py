import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(APP_DIR / "model.pt")))
METRICS_PATH = Path(os.getenv("METRICS_PATH", str(APP_DIR / "metrics.json")))

app = FastAPI(title="Food-101 Classifier (FA23-BCS-132)")

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_model = None
_classes = None
_metrics = None


def _load_artifacts():
    global _model, _classes, _metrics
    if not METRICS_PATH.exists():
        raise RuntimeError(f"Missing metrics file at {METRICS_PATH}")
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Missing model file at {MODEL_PATH}")

    _metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

    classes = ckpt.get("classes")
    if not classes:
        raise RuntimeError("Checkpoint missing 'classes' list")
    _classes = classes

    arch = ckpt.get("arch", "resnet50")
    if arch == "resnet50":
        net = models.resnet50(weights=None)
        net.fc = nn.Linear(net.fc.in_features, len(classes))
    else:
        raise RuntimeError(f"Unsupported architecture: {arch}")

    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    _model = net


@app.on_event("startup")
def startup_event():
    _load_artifacts()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def get_accuracy():
    if _metrics is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "accuracy": float(_metrics["accuracy"]),
        "model_version": str(_metrics["model_version"]),
        "trained_on_batch": str(_metrics["trained_on_batch"]),
        "gpus": int(_metrics["gpus"]),
        "train_minutes": float(_metrics["train_minutes"]),
        "student_id": str(_metrics["student_id"]),
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    if _model is None or _classes is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        raw = await image.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    tensor = EVAL_TRANSFORM(img).unsqueeze(0)
    with torch.inference_mode():
        logits = _model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)

    return {
        "label": _classes[int(idx.item())],
        "confidence": round(float(conf.item()), 4),
    }
