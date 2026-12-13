"""Times ONE full training epoch on 1 GPU and on 2 GPUs (same split/model as train.py).
Run: kaggle kernels push -p benchmark/ --accelerator NvidiaTeslaT4   then read the log."""
import random, time
from pathlib import Path
import torch, torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED, BATCH = 1941833258, 128

def find_food101():
    for m in Path("/kaggle/input").rglob("classes.txt"):
        if m.parent.name == "meta" and (m.parent.parent / "images").is_dir():
            return m.parent.parent
    raise FileNotFoundError("Food-101 not found")

def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train = []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c]); random.Random(seed * 1000 + ci).shuffle(ids)
        train += ids[:round(len(ids) * tr)]
    return sorted(classes), train

class DS(Dataset):
    def __init__(self, s, tf): self.s, self.tf = s, tf
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        p, y = self.s[i]
        with Image.open(p) as im: return self.tf(im.convert("RGB")), y

def timed_epoch(gpu_ids, samples, ncls):
    dev = torch.device("cuda:0")
    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = nn.Linear(net.fc.in_features, ncls)
    net = nn.DataParallel(net.to(dev), device_ids=gpu_ids)
    tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    dl = DataLoader(DS(samples, tf), batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4); sc = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(); net.train()
    torch.cuda.synchronize(); t0 = time.time()
    for x, y in dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"): loss = crit(net(x), y)
        sc.scale(loss).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize()
    return time.time() - t0

n = torch.cuda.device_count(); print(f"GPU count: {n}", flush=True)
food = find_food101(); classes, train = split(SEED, food)
idx = {c: i for i, c in enumerate(classes)}
samples = [(food / "images" / f"{t}.jpg", idx[t.split("/")[0]]) for t in train]
print(f"train images: {len(samples)}", flush=True)
t1 = timed_epoch([0], samples, len(classes)); print(f"1 GPU epoch: {t1:.1f}s", flush=True)
t2 = timed_epoch([0, 1], samples, len(classes)); print(f"2 GPU epoch: {t2:.1f}s", flush=True)
print(f"SPEEDUP = {t1/t2:.2f}x", flush=True)
