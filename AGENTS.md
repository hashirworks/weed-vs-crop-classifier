# Notes for coding agents

Plain facts for setting this project up and running it. `README.md` has the full human guide.

## What this is
PyTorch image classifier (CROP vs WEED seedlings) plus a Streamlit demo. Everything is already trained;
the trained weights are in `models/` and all numbers are in `results/results.json`.

## Set up and run (Windows, PowerShell, from the repo root)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_setup.py            # expect: ALL GOOD
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 5001
```
Demo URL: http://localhost:5001 (port 5001 is fixed in `.streamlit/config.toml` and `run_demo.bat`).
On macOS or Linux use `python3` and `.venv/bin/...`.

## Facts that save time
- Python 3.10 or newer; tested with 3.14.4. Packages: torch, torchvision, streamlit, numpy, pillow,
  matplotlib, scikit-learn. The first `pip install` downloads about 1 GB.
- The first demo start can take about a minute (PyTorch import) before the page renders.
- `app.py` imports from `train.py`, so keep both files together and keep `train.py` importable.
- `models/*.pt` are plain PyTorch state dicts, loaded with `torch.load(..., map_location="cpu")`; there is no
  Git LFS. Build models with `build_model(kind, pretrained=False)`, kind is `efficientnet_b0` or `custom_cnn`.
- Do not retrain on a laptop: full training needs a GPU and the Kaggle dataset (README section 9). Do not
  regenerate `results/` or `models/` unless asked: the report quotes those exact numbers.
- Do not commit `.venv/`, datasets or `__pycache__/` (see `.gitignore`).
- Demo and `check_setup.py` need no internet after the packages are installed.
- Troubleshooting table: README section 11.

## Layout
`app.py` (demo), `train.py` (all ML code, run on Kaggle), `check_setup.py` (self-test), `models/`,
`results/`, `demo_images/`, `report/` (report build scripts), `Weed_vs_Crop_Report.docx|pdf`, `Viva_Guide.*`,
`Weed_vs_Crop_Code.zip` (upload package for the lab).

