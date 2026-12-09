# Weed vs Crop Classification

AI335 Deep Learning semester project, **Track A (Computer Vision)**.
A photo of one young plant goes in, the model answers **CROP** or **WEED**.

We compare a small CNN built from scratch with the modern **EfficientNet-B0**, compare three optimizers
(SGD, SGD with momentum, Adam), measure **CPU against GPU** speed, study overfitting, and test one
improvement (**data augmentation**). A Streamlit web page is the demo.

> **Everything is already trained and included.** You do not need Kaggle, a GPU or the dataset to run the
> demo or to check the results. Just follow "Quick start".

## Contents
1. [Results at a glance](#1-results-at-a-glance)
2. [Quick start (run the demo)](#2-quick-start-run-the-demo)
3. [Check that everything works](#3-check-that-everything-works)
4. [How to use the demo page](#4-how-to-use-the-demo-page)
5. [What is in this folder](#5-what-is-in-this-folder)
6. [Where each course requirement is answered](#6-where-each-course-requirement-is-answered)
7. [Handing in the project](#7-handing-in-the-project)
8. [Viva preparation](#8-viva-preparation)
9. [Train the models again on Kaggle (optional)](#9-train-the-models-again-on-kaggle-optional)
10. [Rebuild the report (optional)](#10-rebuild-the-report-optional)
11. [Troubleshooting](#11-troubleshooting)
12. [Dataset, limits and honest notes](#12-dataset-limits-and-honest-notes)

## 1. Results at a glance
All scores are on the **713 test photos** the models never saw in training.
Macro-F1 gives the CROP and WEED classes the same weight (the data has about 83% weeds).

| Model | Trainable parameters | Accuracy | Macro-F1 | CROP recall | Wrong photos |
|---|---|---|---|---|---|
| Custom CNN (from scratch, Adam) | 389,890 | 91.7% | 84.7% | 69.1% | 59 |
| EfficientNet-B0 + SGD | 3,944,380 | 97.8% | 96.0% | 90.2% | 16 |
| EfficientNet-B0 + SGD with momentum | 3,944,380 | 98.7% | 97.7% | 92.7% | 9 |
| EfficientNet-B0 + Adam | 3,944,380 | 98.3% | 97.0% | 91.9% | 12 |
| EfficientNet-B0 + Adam + augmentation (**final model**) | 3,944,380 | 98.9% | 98.0% | 95.1% | 8 |

- **GPU vs CPU:** 20 training steps took 34.90 s on the CPU and
  1.93 s on a Tesla T4 GPU, so the GPU was **18.1 times faster**.
- **Optimizers:** SGD with momentum and Adam learn much faster than plain SGD.
- **Improvement:** augmentation lowered overfitting and test mistakes went from 12 to
  8. The gain is small and each setting was run once (see the report).
- The report in `Weed_vs_Crop_Report.pdf` has all tables, plots and the discussion.

## 2. Quick start (run the demo)

### Windows (easiest)
1. Install **Python 3.10 or newer** from <https://www.python.org/downloads/> if you do not have it.
   During installation tick **"Add python.exe to PATH"**. (This project was tested with Python 3.14.)
2. Get the project: on GitHub press **Code, Download ZIP** and unzip it, or run `git clone <repo link>`.
3. **Double-click `run_demo.bat`.**
   - The first time it creates a `.venv` folder and installs the packages from `requirements.txt`.
     This needs internet, downloads about 300 MB (mostly PyTorch), needs about 1.3 GB of free disk space and takes 3 to 10 minutes.
   - After that it starts the demo and your browser opens <http://localhost:5001>.
     If the browser does not open, open that address yourself.
   - The page can stay blank for up to a minute on the very first start while PyTorch loads.
4. To stop the demo, close the black window (or press `Ctrl+C` in it).

The next starts take about half a minute and need no internet.

### Windows, by hand (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 5001
```

### macOS or Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.port 5001
```
(`run_demo.bat` only works on Windows.)

## 3. Check that everything works
After the packages are installed, run:
```powershell
.\.venv\Scripts\python.exe check_setup.py
```
(macOS or Linux: `python check_setup.py` with the venv active.)

It takes about 20 seconds and checks the Python version, the packages, all needed files, that both saved
models give the right answers on the 24 demo photos (EfficientNet 24 of 24, custom CNN 22 of 24), and that
port 5001 is free. It ends with `ALL GOOD` or a list of what is wrong.

## 4. How to use the demo page
1. **Model:** choose EfficientNet-B0 (best model) or the Custom CNN.
2. **Photo:** choose "Use a test photo" (24 real photos from the test part, with the true answer shown)
   or "Upload my own photo" (PNG or JPG).
3. The page shows the photo, **CROP** (green) or **WEED** (red), the confidence and both probabilities.
4. Good things to show in the viva:
   - a CROP and a WEED photo with the best model
   - the Custom CNN on **Maize (abadd72ab)**, where it is wrong
   - upload your own photo and say that the model has no "unknown" class: it always answers CROP or WEED.

## 5. What is in this folder
```
run_demo.bat              double-click to start the demo (Windows)
app.py                    the demo web page (Streamlit)
train.py                  ALL the deep learning code: data, both models, 5 experiments, plots
check_setup.py            setup check (section 3)
requirements.txt          packages needed
README.md, AGENTS.md      this guide
Weed_vs_Crop_Report.docx  the written report (Word, editable)
Weed_vs_Crop_Report.pdf   the same report as PDF
Viva_Guide.docx / .md     simple viva help
Weed_vs_Crop_Code.zip     ready-made zip for uploading to the lab GCR
models/                   trained weights: best_model.pt (EfficientNet-B0), custom_cnn.pt
results/                  results.json (every number), split.csv (which photo is in train/val/test),
                          all plots, gpu_log.csv, kaggle_training_log.txt
demo_images/              24 test photos used by the demo and by check_setup.py
report/                   scripts and screenshots used to build the report
.streamlit/config.toml    demo settings (port 5001, light theme)
```

### Where the code is, in `train.py`
| Part | What it does |
|---|---|
| `load_images`, `split_data` | read photos, remove exact copies, make the 70/15/15 split |
| `augment`, `normalize` | image changes (augmentation only for the improvement run) |
| `CustomCNN`, `build_model` | the two models and the freezing of EfficientNet blocks 0-3 |
| `train_run` | training loop, keeps the best validation epoch, then scores on the test part |
| `GpuLogger`, `device_comparison` | GPU usage proof and the CPU vs GPU timing |
| `RUNS` (near the bottom) | the 5 experiments |
| `main` | runs everything and writes `results.json` and the plots |

## 6. Where each course requirement is answered
| Requirement | Where |
|---|---|
| Dataset documentation | report section 2 |
| Exp. 1 baseline | report section 4, `results/class_distribution.png`, `samples.png` |
| Exp. 2 optimizers | report section 5, `results/optimizers.png` |
| Exp. 3 GPU vs CPU | report section 6, `results/cpu_vs_gpu.png`, `gpu_usage.png`, `gpu_log.csv`, `kaggle_training_log.txt` |
| Exp. 4 architectures | report section 7, `results/architectures.png` |
| Exp. 5 generalisation | report section 8, `results/train_vs_val.png`, `confusion_matrices.png`, `wrong_examples.png` |
| Improvement | report section 9, `results/improvement.png`, `augmentation.png` |
| Demo | `run_demo.bat`, report section 10 |

## 7. Handing in the project
1. **Report (hardcopy):** open `Weed_vs_Crop_Report.docx` in Word, write the names and registration numbers
   on the cover page (replace the lines), then **File, Save As, PDF** and print the PDF.
   Do not change the numbers: they come from the real Kaggle run.
2. **Code zip for the lab GCR:** upload `Weed_vs_Crop_Code.zip`. It has the code, trained models and
   results but no `.venv`. After unzipping, `run_demo.bat` works as in section 2.
3. **Demo:** be ready to show section 4.
4. **Viva:** read `Viva_Guide.docx` (section 8).

## 8. Viva preparation
Read `Viva_Guide.docx`. It has the 30-second summary, the numbers to remember, simple explanations of
convolution, pooling, receptive field, EfficientNet, optimizers, GPU speed-up, overfitting, precision and
recall, hard questions with honest answers, and a map of the code.

## 9. Train the models again on Kaggle (optional)
You only need this to repeat the training. The numbers can differ a little (random effects on GPU).

1. Make a free account on <https://www.kaggle.com> and **verify your phone number** (Settings page).
   Without it, GPU and internet do not work.
2. Open the competition <https://www.kaggle.com/competitions/plant-seedlings-classification>, press
   **Join / Late Submission** and accept the rules.
3. Create **New Notebook**. Add the data: **Add Input**, search for "plant seedlings classification" and add the competition.
4. In the notebook settings choose **Accelerator: GPU** (any type; do not pick a specific one, it can wait
   in a queue) and turn **Internet On**.
5. Paste the whole of `train.py` into one cell and run it (or upload it and run `python train.py`).
   It takes about 15 minutes. Do not edit anything.
6. When it prints `DONE`, download from `/kaggle/working`: `best_model.pt`, `custom_cnn.pt`, `results.json`,
   `split.csv`, `gpu_log.csv` and all `.png` files and the `demo_images` folder.
7. Copy the two `.pt` files into `models/`, and the rest into `results/` and `demo_images/`. Run
   `check_setup.py`. (If check_setup says fewer than 22 of 24 demo photos are right, training went wrong.)

Quick test of the code on a laptop with a few photos only (no GPU needed, about 2 minutes). Put some
competition photos in `data_sample/train/<species name>/` (the 12 species folders) and run:
```powershell
.\.venv\Scripts\python.exe train.py --data data_sample --out results_test --epochs 1 --quick
```
The first run also downloads the 20 MB EfficientNet weights from the internet.

## 10. Rebuild the report (optional)
```powershell
.\.venv\Scripts\python.exe -m pip install python-docx
.\.venv\Scripts\python.exe report\make_report.py
powershell -File report\export_pdf.ps1
```
The first command installs the Word-file library, the second writes the `.docx` from `results/results.json`
and the plots, and the third makes the PDF (it needs Microsoft Word installed).

## 11. Troubleshooting
| Problem | What to do |
|---|---|
| `Python was not found` or the bat says Python is missing | Install Python from python.org and tick "Add python.exe to PATH". Close and reopen the window, then try again. |
| Installation fails or is very slow | Check the internet. Run `.\.venv\Scripts\python.exe -m pip install --upgrade pip`, then run `run_demo.bat` again. If a package has no version for your Python, install Python 3.12 or 3.13. |
| Browser shows a blank page | Wait up to one minute on the first start. Press F5. |
| Browser does not open | Open <http://localhost:5001> yourself. |
| `Port 5001 is already in use` | Another demo window is open: close it. Or find it: `netstat -ano \| findstr :5001`, then `taskkill /PID <number> /F`. |
| `ModuleNotFoundError` | The packages are not installed in the `.venv`. Run the "by hand" install lines in section 2. |
| Windows SmartScreen warns about the .bat | Choose "More info", "Run anyway". The file only runs the commands you can read inside it. |
| Antivirus blocks `.venv` creation | Allow the project folder, or run the PowerShell lines in section 2 by hand. |
| Model file missing or very small | Download the whole ZIP again. The models are normal files in the repo (no Git LFS needed): `best_model.pt` is about 16 MB. |
| Streamlit asks for an email | Not needed: `.streamlit/config.toml` turns it off. If you still see it, press Enter. |
| Nothing happens when a photo is uploaded | Only PNG, JPG and JPEG files work. A broken file shows a red message. |
| `check_setup.py` says a file is missing | Re-download the project; do not delete files from `models/`, `results/` or `demo_images/`. |
| Demo is slow | The first photo after a start takes a moment while the model loads. After that, each photo needs well under a second on a normal CPU. |

## 12. Dataset, limits and honest notes
- **Dataset:** Plant Seedlings Classification, Kaggle, 4,747 labelled photos
  (3 exact copies removed), 12 species, CC BY-SA 4.0.
  <https://www.kaggle.com/competitions/plant-seedlings-classification>
  (Giselsson et al., "A Public Image Database for Benchmark of Plant Seedling Classification Algorithms", 2017).
  The 24 photos in `demo_images/` come from this dataset and keep its license.
- **Two classes:** CROP = Maize, Common wheat, Sugar beet. WEED = the other 9 species.
- **Split:** 70% / 15% / 15% (3,322 / 712 / 713), stratified by
  species, seed 42, saved in `results/split.csv`. The best epoch and the final model were chosen with the
  validation part only. The test part was used only for the final scores.
- **Limits:** lab photos with gravel and rulers, not real fields; the same plant may appear in several
  photos (near-copies can be in both train and test, so scores may be slightly optimistic); only one run per
  setting, so small differences (for example Adam against momentum) are not proof; the model has no
  "unknown" class. It is a study project, not a farming tool.
- Training was done on a Kaggle **Tesla T4** GPU with PyTorch 2.11.0+cu130.
  The CPU timing used the Intel(R) Xeon(R) CPU @ 2.00GHz that Kaggle provides (2 threads).
