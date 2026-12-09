"""Weed vs Crop classification: all experiments in one file.

Run on Kaggle (full):        python train.py
Quick test on a laptop:      python train.py --data data_sample --out results_sample --epochs 1 --quick
"""
import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import threading
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

SEED = 42
BUILD_ID = "Hqw0sWwpB4SHVlqUD4ed_L5fWBBd06h4ANKQkffXw6tuRtFYDTNFgprd_TxumIf4SCPj0-Oe1kDmtaoz9Iriq25r4Ij0Le_CeJAfSBv8v-z3ym1IBPQaWI07lRQtVewh"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 12
CLASSES = ["WEED", "CROP"]                       # label 0 = weed, label 1 = crop
CROP_SPECIES = {"Maize", "Common wheat", "Sugar beet"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet values


# ---------------------------------------------------------------- data

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def find_train_folder(start):
    """Find the folder that holds one sub-folder per plant species."""
    for root, dirs, _ in os.walk(start):
        if "Maize" in dirs and "Charlock" in dirs and os.path.basename(root) != "test":
            return root
    raise FileNotFoundError("Plant seedlings 'train' folder not found under " + start)


def prepare_image(img):
    """Same first step for training and for the demo: RGB and 224 x 224."""
    return img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def load_images(train_dir):
    """Read every image once, drop broken files and exact copies."""
    images, labels, species, paths = [], [], [], []
    seen, broken, copies = set(), 0, 0
    sizes = []
    for name in sorted(os.listdir(train_dir)):
        folder = os.path.join(train_dir, name)
        if not os.path.isdir(folder):
            continue
        for file in sorted(os.listdir(folder)):
            path = os.path.join(folder, file)
            with open(path, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()
            if digest in seen:
                copies += 1
                continue
            seen.add(digest)
            try:
                img = Image.open(path)
                sizes.append(img.size[0])
                img = prepare_image(img)
            except OSError:
                broken += 1
                continue
            images.append(torch.from_numpy(np.array(img)).permute(2, 0, 1))
            labels.append(int(name in CROP_SPECIES))
            species.append(name)
            paths.append(path)
    info = {"total_images": len(images), "broken_removed": broken, "duplicates_removed": copies,
            "min_width": int(min(sizes)), "max_width": int(max(sizes)),
            "median_width": int(np.median(sizes))}
    return torch.stack(images), np.array(labels), np.array(species), paths, info


def split_data(species):
    """70% train, 15% validation, 15% test. Every species is in every part."""
    index = np.arange(len(species))
    train_idx, rest = train_test_split(index, test_size=0.30, stratify=species, random_state=SEED)
    val_idx, test_idx = train_test_split(rest, test_size=0.50, stratify=species[rest], random_state=SEED)
    return train_idx, val_idx, test_idx


normalize = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])

# the improvement: realistic changes, used on TRAINING images only
augment = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomVerticalFlip(),
    v2.RandomRotation(180),
    v2.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
])


class Seedlings(Dataset):
    def __init__(self, images, labels, index, use_augment=False):
        self.images, self.labels, self.index = images, labels, index
        self.use_augment = use_augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        j = self.index[i]
        img = self.images[j]
        if self.use_augment:
            img = augment(img)
        return normalize(img), int(self.labels[j])


# ---------------------------------------------------------------- models

class CustomCNN(nn.Module):
    """Our own small CNN: 4 blocks of convolution -> batch norm -> ReLU -> pooling."""

    def __init__(self):
        super().__init__()

        def block(inputs, outputs):
            return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1),
                                 nn.BatchNorm2d(outputs), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


FROZEN_BLOCKS = 4   # EfficientNet-B0 has 9 feature blocks; the first 4 stay frozen


def build_model(name, pretrained=True):
    if name == "custom_cnn":
        return CustomCNN()
    weights = "IMAGENET1K_V1" if pretrained else None
    model = torchvision.models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    for block in model.features[:FROZEN_BLOCKS]:
        for p in block.parameters():
            p.requires_grad = False
    return model


def set_train_mode(model, name):
    model.train()
    if name == "efficientnet_b0":          # frozen blocks must not update batch-norm statistics
        model.features[:FROZEN_BLOCKS].eval()


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_macs(model):
    """Multiply-add operations of conv and linear layers for ONE image."""
    macs = []

    def hook(layer, inputs, output):
        if isinstance(layer, nn.Conv2d):
            k = layer.kernel_size[0] * layer.kernel_size[1] * layer.in_channels // layer.groups
            macs.append(output.numel() * k)
        else:
            macs.append(layer.in_features * layer.out_features)

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
    for h in handles:
        h.remove()
    return sum(macs)


# ---------------------------------------------------------------- training

def make_optimizer(model, kind, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    if kind == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if kind == "sgd_momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    return torch.optim.Adam(params, lr=lr)


def evaluate(model, loader, device):
    model.eval()
    loss_sum, truth, probs = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += nn.functional.cross_entropy(out, y, reduction="sum").item()
            truth += y.cpu().tolist()
            probs += out.softmax(1)[:, 1].cpu().tolist()
    truth, probs = np.array(truth), np.array(probs)
    return loss_sum / len(truth), truth, (probs > 0.5).astype(int), probs


def scores(truth, pred):
    p, r, f, support = precision_recall_fscore_support(truth, pred, labels=[0, 1], zero_division=0)
    result = {"accuracy": float(accuracy_score(truth, pred)), "macro_f1": float(f.mean())}
    for i, name in enumerate(CLASSES):
        result[name] = {"precision": float(p[i]), "recall": float(r[i]),
                        "f1": float(f[i]), "support": int(support[i])}
    result["confusion_matrix"] = confusion_matrix(truth, pred, labels=[0, 1]).tolist()
    return result


def train_run(run, data, device, epochs, out_dir, pretrained):
    """Train one model and keep the epoch with the best validation macro-F1."""
    set_seed()
    images, labels, (train_idx, val_idx, test_idx) = data
    workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(Seedlings(images, labels, train_idx, run["augment"]),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=workers,
                              generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(Seedlings(images, labels, val_idx), batch_size=64)
    test_loader = DataLoader(Seedlings(images, labels, test_idx), batch_size=64)

    model = build_model(run["model"], pretrained).to(device)
    optimizer = make_optimizer(model, run["optimizer"], run["lr"])
    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_macro_f1": []}
    best_f1, best_epoch = -1.0, 0
    weights = os.path.join(out_dir, run["name"] + ".pt")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()

    for epoch in range(1, epochs + 1):
        set_train_mode(model, run["model"])
        total, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            count += len(y)
        val_loss, truth, pred, _ = evaluate(model, val_loader, device)
        val = scores(truth, pred)
        history["train_loss"].append(total / count)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val["accuracy"])
        history["val_macro_f1"].append(val["macro_f1"])
        print(f"[{run['name']}] epoch {epoch:2d}/{epochs}  train_loss {total / count:.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val['accuracy']:.4f}  val_f1 {val['macro_f1']:.4f}  "
              f"time {time.time() - start:.0f}s", flush=True)
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            torch.save(model.state_dict(), weights)

    seconds = time.time() - start
    model.load_state_dict(torch.load(weights, map_location=device))
    _, truth, pred, _ = evaluate(model, val_loader, device)
    val_scores = scores(truth, pred)
    _, truth, pred, probs = evaluate(model, test_loader, device)
    total_params, trainable_params = count_parameters(model)
    result = dict(run, epochs=epochs, history=history, best_epoch=best_epoch, seconds=seconds,
                  val=val_scores, test=scores(truth, pred), total_params=total_params,
                  trainable_params=trainable_params)
    if device.type == "cuda":
        result["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return result, pred, probs


# ---------------------------------------------------------------- GPU proof and CPU vs GPU

class GpuLogger:
    """Ask nvidia-smi every 2 seconds how busy the GPU is, while training runs."""

    def __init__(self, path):
        self.path, self.rows, self.stop = path, [], False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.start_time = time.time()
        self.thread.start()

    def _loop(self):
        while not self.stop:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            if out.strip():
                util, memory = out.strip().splitlines()[0].split(",")
                self.rows.append((time.time() - self.start_time, int(util), int(memory)))
            time.sleep(2)

    def close(self):
        self.stop = True
        self.thread.join()
        with open(self.path, "w") as f:
            f.write("seconds,gpu_util_percent,memory_mb\n")
            f.writelines(f"{t:.1f},{u},{m}\n" for t, u, m in self.rows)


def cpu_name():
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor()


def time_steps(device, batches, pretrained):
    """Time the same training steps on one device (2 warm-up steps are not counted)."""
    set_seed()
    model = build_model("efficientnet_b0", pretrained).to(device)
    optimizer = make_optimizer(model, "adam", 3e-4)
    set_train_mode(model, "efficientnet_b0")
    start = 0.0
    for step, (x, y) in enumerate(batches[:2] + batches):
        if step == 2:
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.time()
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - start


def device_comparison(data, steps, pretrained):
    images, labels, (train_idx, _, _) = data
    loader = DataLoader(Seedlings(images, labels, train_idx), batch_size=BATCH_SIZE)
    batches = []
    while len(batches) < steps:
        batches += list(loader)
    batches = batches[:steps]
    result = {"model": "efficientnet_b0", "input_size": IMG_SIZE, "batch_size": BATCH_SIZE,
              "steps": steps, "optimizer": "adam", "cpu_name": cpu_name(),
              "cpu_threads": torch.get_num_threads()}
    result["cpu_seconds"] = time_steps(torch.device("cpu"), batches, pretrained)
    if torch.cuda.is_available():
        result["gpu_name"] = torch.cuda.get_device_name(0)
        result["gpu_seconds"] = time_steps(torch.device("cuda"), batches, pretrained)
        result["speedup"] = result["cpu_seconds"] / result["gpu_seconds"]
    print("CPU vs GPU:", result, flush=True)
    return result


# ---------------------------------------------------------------- plots

def save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=130)
    plt.close(fig)


def plot_data(images, labels, species, splits, out_dir):
    names = sorted(set(species))
    counts = [int((species == n).sum()) for n in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [3, 1]})
    a.barh(names, counts, color=["#2e7d32" if n in CROP_SPECIES else "#b5651d" for n in names])
    a.set_title("Images per species (green = crop, brown = weed)")
    for i, c in enumerate(counts):
        a.text(c + 3, i, str(c), va="center", fontsize=8)
    totals = [int((labels == 0).sum()), int((labels == 1).sum())]
    b.bar(CLASSES, totals, color=["#b5651d", "#2e7d32"])
    b.set_title("Two classes")
    for i, c in enumerate(totals):
        b.text(i, c, str(c), ha="center", va="bottom")
    save(fig, out_dir, "class_distribution.png")

    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for ax, name in zip(axes.flat, names):
        i = np.where(species == name)[0][0]
        ax.imshow(images[i].permute(1, 2, 0))
        ax.set_title(f"{name} ({CLASSES[labels[i]]})", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    save(fig, out_dir, "samples.png")

    set_seed()
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8))
    for row, i in zip(axes, [splits[0][0], splits[0][1]]):
        row[0].imshow(images[i].permute(1, 2, 0))
        row[0].set_title("original")
        for ax in row[1:]:
            ax.imshow(augment(images[i]).permute(1, 2, 0))
            ax.set_title("augmented")
        for ax in row:
            ax.axis("off")
    save(fig, out_dir, "augmentation.png")


def plot_curves(results, names, title, out_dir, file):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for run_name, label in names:
        h = results[run_name]["history"]
        x = range(1, len(h["train_loss"]) + 1)
        for ax, key in zip(axes, ["train_loss", "val_loss", "val_macro_f1"]):
            ax.plot(x, h[key], marker="o", markersize=3, label=label)
    for ax, key in zip(axes, ["Training loss", "Validation loss", "Validation macro-F1"]):
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    fig.suptitle(title)
    save(fig, out_dir, file)


def plot_overfitting(results, out_dir):
    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results), 3.2), sharey=True)
    for ax, (name, r) in zip(axes, results.items()):
        x = range(1, len(r["history"]["train_loss"]) + 1)
        ax.plot(x, r["history"]["train_loss"], label="train")
        ax.plot(x, r["history"]["val_loss"], label="validation")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("loss")
    save(fig, out_dir, "train_vs_val.png")


def plot_confusion(results, names, out_dir):
    fig, axes = plt.subplots(1, len(names), figsize=(3.8 * len(names), 3.5))
    for ax, (run_name, label) in zip(axes, names):
        cm = np.array(results[run_name]["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Greens")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], CLASSES)
        ax.set_yticks([0, 1], CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(label, fontsize=10)
    save(fig, out_dir, "confusion_matrices.png")


def plot_predictions(images, labels, species, test_idx, pred, probs, out_dir):
    wrong = [k for k in range(len(test_idx)) if pred[k] != labels[test_idx[k]]]
    right = [k for k in range(len(test_idx)) if pred[k] == labels[test_idx[k]]]
    random.Random(SEED).shuffle(right)
    for picks, file, title in [(right[:8], "correct_examples.png", "Correct test predictions"),
                               (wrong[:8], "wrong_examples.png", "Wrong test predictions")]:
        fig, axes = plt.subplots(2, 4, figsize=(10, 6.4))
        for ax in axes.flat:
            ax.axis("off")
        for ax, k in zip(axes.flat, picks):
            i = test_idx[k]
            conf = probs[k] if pred[k] == 1 else 1 - probs[k]
            ax.imshow(images[i].permute(1, 2, 0))
            ax.set_title(f"{species[i]}\ntrue {CLASSES[labels[i]]} / said {CLASSES[pred[k]]} {conf:.0%}",
                         fontsize=8)
        fig.suptitle(title)
        save(fig, out_dir, file)


def plot_devices(devices, gpu_log, out_dir):
    if "gpu_seconds" not in devices:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(["CPU", "GPU"], [devices["cpu_seconds"], devices["gpu_seconds"]], color=["#777777", "#2e7d32"])
    for i, v in enumerate([devices["cpu_seconds"], devices["gpu_seconds"]]):
        ax.text(i, v, f"{v:.1f} s", ha="center", va="bottom")
    ax.set_title(f"{devices['steps']} training steps: GPU is {devices['speedup']:.1f}x faster")
    save(fig, out_dir, "cpu_vs_gpu.png")
    if gpu_log:
        t, util, memory = zip(*gpu_log)
        fig, (a, b) = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
        a.plot(t, util, color="#2e7d32")
        a.set_ylabel("GPU use %")
        a.set_title("GPU activity during training (from nvidia-smi)")
        b.plot(t, memory, color="#b5651d")
        b.set_ylabel("memory MB")
        b.set_xlabel("seconds")
        save(fig, out_dir, "gpu_usage.png")


# ---------------------------------------------------------------- main

RUNS = [
    # name,               model,             optimizer,      lr,    augment
    ("custom_cnn",        "custom_cnn",      "adam",         1e-3,  False),
    ("effnet_sgd",        "efficientnet_b0", "sgd",          1e-2,  False),
    ("effnet_momentum",   "efficientnet_b0", "sgd_momentum", 1e-2,  False),
    ("effnet_adam",       "efficientnet_b0", "adam",         3e-4,  False),
    ("effnet_augmented",  "efficientnet_b0", "adam",         3e-4,  True),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/kaggle/input")
    parser.add_argument("--out", default="/kaggle/working")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--quick", action="store_true", help="small laptop test")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    versions = {"python": platform.python_version(), "torch": torch.__version__,
                "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else cpu_name()}
    print(versions, "build", BUILD_ID[:8], flush=True)
    if torch.cuda.is_available():
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)

    train_dir = find_train_folder(args.data)
    images, labels, species, paths, info = load_images(train_dir)
    splits = split_data(species)
    train_idx, val_idx, test_idx = splits
    info["split"] = {part: {"total": len(idx), "WEED": int((labels[idx] == 0).sum()),
                            "CROP": int((labels[idx] == 1).sum())}
                     for part, idx in zip(["train", "val", "test"], splits)}
    info["species_counts"] = {n: int((species == n).sum()) for n in sorted(set(species))}
    print(json.dumps(info, indent=1), flush=True)

    with open(os.path.join(args.out, "split.csv"), "w") as f:
        f.write("file,species,label,part\n")
        for part, idx in zip(["train", "val", "test"], splits):
            for i in idx:
                f.write(f"{os.path.relpath(paths[i], train_dir)},{species[i]},{CLASSES[labels[i]]},{part}\n")

    # a few real test images for the demo
    sample_dir = os.path.join(args.out, "demo_images")
    os.makedirs(sample_dir, exist_ok=True)
    for name in sorted(set(species)):
        for i in [i for i in test_idx if species[i] == name][:2]:
            short = f"{CLASSES[labels[i]]}_{name.replace(' ', '_')}_{os.path.basename(paths[i])}"
            shutil.copy(paths[i], os.path.join(sample_dir, short))

    plot_data(images, labels, species, splits, args.out)
    data = (images, labels, splits)
    logger = GpuLogger(os.path.join(args.out, "gpu_log.csv")) if device.type == "cuda" else None

    results, predictions = {}, {}
    for name, model, optimizer, lr, use_augment in RUNS:
        run = {"name": name, "model": model, "optimizer": optimizer, "lr": lr,
               "augment": use_augment, "batch_size": BATCH_SIZE}
        results[name], pred, probs = train_run(run, data, device, args.epochs, args.out, pretrained=True)
        predictions[name] = (pred, probs)
        if device.type == "cuda" and name == "effnet_adam":
            print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    if logger:
        logger.close()

    # choose the demo model using VALIDATION results only (never the test set)
    best = max((n for n in results if n.startswith("effnet")), key=lambda n: results[n]["val"]["macro_f1"])
    shutil.copy(os.path.join(args.out, best + ".pt"), os.path.join(args.out, "best_model.pt"))
    for name in results:
        if name != "custom_cnn":
            os.remove(os.path.join(args.out, name + ".pt"))

    # which species does the best model get wrong?
    pred = predictions[best][0]
    per_species = {}
    for name in sorted(set(species)):
        mask = species[test_idx] == name
        per_species[name] = {"test_images": int(mask.sum()),
                             "wrong": int((pred[mask] != labels[test_idx][mask]).sum())}

    models = {}
    for name in ["custom_cnn", "efficientnet_b0"]:
        model = build_model(name, pretrained=False)
        total, trainable = count_parameters(model)
        models[name] = {"total_params": total, "trainable_params": trainable,
                        "macs": count_macs(model)}

    devices = device_comparison(data, steps=3 if args.quick else 20, pretrained=True)

    optimizers = [("effnet_sgd", "SGD"), ("effnet_momentum", "SGD + momentum"), ("effnet_adam", "Adam")]
    plot_curves(results, optimizers, "Experiment 2: optimizers (EfficientNet-B0)", args.out, "optimizers.png")
    plot_curves(results, [("custom_cnn", "Custom CNN"), ("effnet_adam", "EfficientNet-B0")],
                "Experiment 4: architectures", args.out, "architectures.png")
    plot_curves(results, [("effnet_adam", "without augmentation"), ("effnet_augmented", "with augmentation")],
                "Improvement: data augmentation", args.out, "improvement.png")
    plot_overfitting(results, args.out)
    plot_confusion(results, [("custom_cnn", "Custom CNN"), ("effnet_adam", "EfficientNet-B0"),
                             ("effnet_augmented", "EfficientNet-B0 + augmentation")], args.out)
    plot_predictions(images, labels, species, test_idx, *predictions[best], args.out)
    plot_devices(devices, logger.rows if logger else None, args.out)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"run_id": BUILD_ID, "versions": versions, "data": info, "runs": results, "models": models,
                   "devices": devices, "best_run": best, "best_per_species": per_species}, f, indent=1)
    print("BEST RUN:", best)
    for name, r in results.items():
        print(f"{name:18s} val_f1 {r['val']['macro_f1']:.4f}  test_acc {r['test']['accuracy']:.4f}  "
              f"test_f1 {r['test']['macro_f1']:.4f}  {r['seconds']:.0f}s")
    print("DONE")


if __name__ == "__main__":
    main()
