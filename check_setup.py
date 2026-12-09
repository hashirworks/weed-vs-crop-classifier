"""Checks that the project is set up correctly.   Run:  python check_setup.py

It takes about 20 seconds and prints PASS or FAIL for each step.
"""
import json
import socket
import sys
from pathlib import Path

HERE = Path(__file__).parent
problems = []


def step(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        problems.append(name)


step("Python 3.10 or newer", sys.version_info >= (3, 10), sys.version.split()[0])

for package in ["torch", "torchvision", "streamlit", "numpy", "PIL", "matplotlib", "sklearn"]:
    try:
        module = __import__(package)
        step(f"package {package}", True, getattr(module, "__version__", ""))
    except ImportError:
        step(f"package {package}", False, "run: pip install -r requirements.txt")

for name in ["app.py", "train.py", "requirements.txt", "run_demo.bat", ".streamlit/config.toml",
             "models/best_model.pt", "models/custom_cnn.pt", "results/results.json", "results/split.csv"]:
    step(f"file {name}", (HERE / name).exists())

photos = sorted((HERE / "demo_images").glob("*.png"))
step("demo photos found", len(photos) >= 20, f"{len(photos)} photos")

if not problems:
    import numpy as np
    import torch
    from PIL import Image

    sys.path.insert(0, str(HERE))
    from train import build_model, normalize, prepare_image

    for kind, file, need in [("efficientnet_b0", "best_model.pt", 22), ("custom_cnn", "custom_cnn.pt", 15)]:
        model = build_model(kind, pretrained=False)
        model.load_state_dict(torch.load(HERE / "models" / file, map_location="cpu"))
        model.eval()
        right = 0
        for photo in photos:
            x = torch.from_numpy(np.array(prepare_image(Image.open(photo)))).permute(2, 0, 1)
            with torch.no_grad():
                crop = model(normalize(x).unsqueeze(0)).softmax(1)[0, 1].item()
            right += ("CROP" if crop > 0.5 else "WEED") == photo.name.split("_")[0]
        step(f"{file} predicts the demo photos", right >= need, f"{right} of {len(photos)} right")

    results = json.loads((HERE / "results" / "results.json").read_text())
    final = results["runs"][results["best_run"]]["test"]
    print(f"\nSaved final model: test accuracy {final['accuracy']:.2%}, macro-F1 {final['macro_f1']:.2%}")

with socket.socket() as s:
    busy = s.connect_ex(("localhost", 5001)) == 0
step("port 5001 is free", not busy, "something already uses it - close it or see README Troubleshooting" if busy else "")

print("\nALL GOOD - run run_demo.bat" if not problems else f"\n{len(problems)} problem(s): {', '.join(problems)}")
sys.exit(1 if problems else 0)
