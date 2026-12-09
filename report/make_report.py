"""Build the Word report. Every number is read from results/results.json."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).parent
ROOT = HERE.parent
RES = ROOT / "results"
SHOTS = HERE / "shots"
R = json.loads((RES / "results.json").read_text())
runs, data, dev = R["runs"], R["data"], R["devices"]
GREEN = RGBColor(0x1B, 0x5E, 0x20)


def pct(x):
    return f"{100 * x:.2f}%"


def errors(run, part="test"):
    cm = runs[run][part]["confusion_matrix"]
    return cm[0][1] + cm[1][0]


def first_epoch_over(run, level):
    for i, v in enumerate(runs[run]["history"]["val_macro_f1"], 1):
        if v >= level:
            return str(i)
    return "never"


# ------------------------------------------------------------ architecture diagram
def diagram():
    fig, ax = plt.subplots(figsize=(10, 3.3))

    def row(y, title, boxes, colors):
        ax.text(0, y + 0.78, title, fontsize=10, fontweight="bold")
        width = 10 / len(boxes)
        for i, (text, color) in enumerate(zip(boxes, colors)):
            ax.add_patch(plt.Rectangle((i * width, y), width - 0.22, 0.65, fc=color, ec="#333333"))
            ax.text(i * width + (width - 0.22) / 2, y + 0.325, text, ha="center", va="center", fontsize=8)
            if i < len(boxes) - 1:
                ax.annotate("", xy=((i + 1) * width, y + 0.325), xytext=((i + 1) * width - 0.22, y + 0.325),
                            arrowprops=dict(arrowstyle="->"))

    t, f, h = "#c8e6c9", "#dddddd", "#ffe0b2"
    row(1.4, "Custom CNN (all layers trained from scratch)",
        ["input\n224x224x3", "block 1\n32 filters", "block 2\n64 filters", "block 3\n128 filters",
         "block 4\n256 filters", "average pool\ndropout 0.3", "linear\n2 classes"], ["white", t, t, t, t, h, h])
    row(0.0, "EfficientNet-B0 (grey = frozen, green = fine-tuned, orange = new layer)",
        ["input\n224x224x3", "stem conv +\nMBConv 1-3\n(blocks 0-3)", "MBConv 4-5\n(blocks 4-5)",
         "MBConv 6-7\n(blocks 6-7)", "1x1 conv\n1280 channels", "average pool\ndropout 0.2",
         "linear\n2 classes"], ["white", f, t, t, t, "white", h])
    ax.set_xlim(-0.05, 10)
    ax.set_ylim(-0.1, 2.4)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "architecture_diagram.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------ document helpers
doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Inches(8.27), Inches(11.69)
for side in ("left_margin", "right_margin"):
    setattr(section, side, Inches(0.9))
section.top_margin = section.bottom_margin = Inches(0.8)
normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Calibri", Pt(11)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.08
for name, size in (("Heading 1", 15), ("Heading 2", 12.5)):
    style = doc.styles[name]
    style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), GREEN
    style.paragraph_format.space_before = Pt(10)
    style.paragraph_format.space_after = Pt(6)

H1 = lambda text: doc.add_heading(text, level=1)
H2 = lambda text: doc.add_heading(text, level=2)
P = doc.add_paragraph


def bullets(items):
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def shade(cell, color):
    tc = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:fill"), color)
    tc.append(s)


def table(rows, widths=None, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(value)
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.keep_with_next = i < len(rows) - 1
            par.runs[0].font.size = Pt(size)
            if i == 0:
                par.runs[0].bold = True
                shade(cell, "DCEDC8")
            if widths:
                cell.width = Inches(widths[j])
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def figure(path, caption, width=6.4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = c.add_run(caption)
    run.italic, run.font.size = True, Pt(9)


def page_number():
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    p._p.append(field)
    section.different_first_page_header_footer = True


diagram()
page_number()

# ------------------------------------------------------------ cover
def centre(text, size, bold=False, color=None, after=10):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after)
    run = p.add_run(text)
    run.font.size, run.bold = Pt(size), bold
    if color:
        run.font.color.rgb = color


centre("", 11, after=60)
centre("AI335 — Deep Learning", 14)
centre("Semester Project", 14, after=30)
centre("Weed vs Crop Classification", 26, True, GREEN)
centre("Comparative Study and Improvement of Deep Learning Models", 13)
centre("Track A: Computer Vision (CNN)", 12, after=80)
for i in (1, 2, 3):
    centre(f"Name: ______________________      Reg. No: ______________", 12, after=18)
centre("Section: B", 12, after=18)
centre("Instructor: ______________________", 12, after=18)
centre("December 2026", 12)
doc.add_page_break()

# ------------------------------------------------------------ 1 introduction
best = R["best_run"]
b = runs[best]["test"]
H1("1. Introduction")
P("Farmers need to remove weeds early, while the plants are still small. In this project a deep learning "
  "model looks at a photo of one seedling and decides if it is a CROP or a WEED. This is image "
  "classification (one photo gives one label). It does not find the position of plants in a field.")
P(f"We built a small CNN ourselves and compared it with a modern network, EfficientNet-B0. We compared three "
  f"optimizers, measured CPU against GPU speed, studied overfitting, and tested one improvement (data "
  f"augmentation). The final model reaches {pct(b['accuracy'])} accuracy and {pct(b['macro_f1'])} macro-F1 "
  f"on {data['split']['test']['total']} test photos it never saw in training.")

# ------------------------------------------------------------ 2 dataset
H1("2. Dataset")
counts = data["species_counts"]
total = data["total_images"]
crop_total = sum(data["split"][p]["CROP"] for p in data["split"])
table([["Item", "Detail"],
       ["Name", "Plant Seedlings Classification (Kaggle competition)"],
       ["Link", "https://www.kaggle.com/competitions/plant-seedlings-classification"],
       ["License", "CC BY-SA 4.0"],
       ["Approval", "Approved by the lab instructor before training"],
       ["Labelled images", f"4,750 given; {data['duplicates_removed']} exact copies removed; "
                           f"{total:,} used; {data['broken_removed']} broken files"],
       ["Classes used", "2: CROP (Maize, Common wheat, Sugar beet) and WEED (9 other species)"],
       ["Input", f"Colour PNG, width {data['min_width']} to {data['max_width']} px (median "
                 f"{data['median_width']}); resized to 224 x 224 x 3"],
       ["Class balance", f"WEED {total - crop_total:,} ({pct((total - crop_total) / total)}), "
                         f"CROP {crop_total:,} ({pct(crop_total / total)})"]], widths=[1.4, 5.0])
P("The competition also has a test folder without labels. We did not use it, because we cannot measure "
  "performance without true answers. All three of our parts come from the labelled folder.")
figure(RES / "class_distribution.png", "Figure 1. Images per species and per class", 6.3)
figure(RES / "samples.png", "Figure 2. One example of each of the 12 species", 5.0)
H2("2.1 Preprocessing and augmentation")
bullets(["Convert to RGB and resize to 224 x 224.",
         "Scale pixels to 0–1 and normalise with the ImageNet mean and standard deviation (needed by the "
         "pretrained network; used for both models so the comparison is fair).",
         "Augmentation (only in the improvement run, only on training images): horizontal and vertical flip, "
         "rotation up to 180°, random crop (70–100% of the image) and small brightness / contrast changes."])
H2("2.2 Train, validation and test split")
P("We split 70% / 15% / 15% with a fixed random seed (42). The split is stratified by species, so every "
  "species appears in all three parts. The same split is used in every experiment and is saved in split.csv.")
table([["Part", "Total", "WEED", "CROP", "Used for"]] +
      [[n, data["split"][k]["total"], data["split"][k]["WEED"], data["split"][k]["CROP"], use]
       for n, k, use in [("Train", "train", "Learning the weights"),
                         ("Validation", "val", "Choosing the best epoch and model"),
                         ("Test", "test", "Final score only")]], widths=[1.1, .8, .8, .8, 2.8])
H2("2.3 Challenges and limitations")
always_weed = data["split"]["test"]["WEED"] / data["split"]["test"]["total"]
bullets([f"Imbalance: a model that always says WEED would already get {pct(always_weed)} test accuracy. "
         "So we mainly use macro-F1, which treats both classes equally.",
         "Young plants of different species look alike, especially thin grass-like leaves.",
         "Photos were taken in trays with gravel and rulers. Real fields look different.",
         "Leakage risk: the same plant may be photographed on different days. We removed only exact copies, "
         "so near-copies can still be in both train and test. The scores may be a little optimistic."])

# ------------------------------------------------------------ 3 models
H1("3. Models")
H2("3.1 Baseline: Custom CNN")
P("Our own network has four blocks. Each block is a 3x3 convolution, batch normalisation, ReLU and 2x2 max "
  "pooling. Convolution filters learn local patterns (edges, then textures, then leaf shapes). Pooling halves "
  "the image size, so deeper layers see a larger part of the photo (a larger receptive field). At the end, "
  "global average pooling, dropout (0.3) and one linear layer give the two class scores.")
table([["Layer", "Output size", "Parameters"],
       ["Block 1 (conv 3→32)", "32 x 112 x 112", "960"],
       ["Block 2 (conv 32→64)", "64 x 56 x 56", "18,624"],
       ["Block 3 (conv 64→128)", "128 x 28 x 28", "74,112"],
       ["Block 4 (conv 128→256)", "256 x 14 x 14", "295,680"],
       ["Average pool + dropout + linear", "2", "514"],
       ["Total", "", f"{R['models']['custom_cnn']['total_params']:,}"]], widths=[2.8, 1.8, 1.2])
H2("3.2 Modern model: EfficientNet-B0")
P("EfficientNet-B0 (Tan and Le, 2019) is built from MBConv blocks. Its main ideas are:")
bullets(["Depthwise separable convolution: first filter each channel alone, then mix channels with a 1x1 "
         "convolution. This needs far fewer calculations than a normal convolution.",
         "Inverted bottleneck with skip connection: widen the channels, filter, narrow again, and add the input.",
         "Squeeze-and-excitation: the block learns which channels are important and gives them more weight.",
         "Compound scaling: depth, width and image size are grown together (B0 is the smallest version).",
         "SiLU activation, a smooth version of ReLU."])
P("We start from ImageNet pretrained weights. The first 4 of its 9 feature blocks (indexes 0–3) are frozen, "
  "including their batch-norm statistics, because early filters (edges, colours) are general. Blocks 4–8 are "
  "fine-tuned and the final 1000-class layer is replaced by a new 2-class layer.")
figure(HERE / "architecture_diagram.png", "Figure 3. The two architectures", 6.4)
m_c, m_e = R["models"]["custom_cnn"], R["models"]["efficientnet_b0"]
table([["Model", "Total parameters", "Trainable", "Multiply-adds per image"],
       ["Custom CNN", f"{m_c['total_params']:,}", f"{m_c['trainable_params']:,}", f"{m_c['macs'] / 1e9:.2f} billion"],
       ["EfficientNet-B0", f"{m_e['total_params']:,}", f"{m_e['trainable_params']:,}",
        f"{m_e['macs'] / 1e9:.2f} billion"]], widths=[1.7, 1.6, 1.4, 1.8])
H2("3.3 Training budget (same for all runs)")
v = R["versions"]
P(f"12 epochs, batch size 32, cross-entropy loss, seed 42, one Tesla T4 GPU on Kaggle "
  f"(PyTorch {v['torch']}, CUDA {v['cuda']}, Python {v['python']}). In each run we keep the epoch with the best "
  "validation macro-F1. Differences between runs: the custom CNN starts from random weights and uses learning "
  "rate 0.001; EfficientNet-B0 is pretrained and uses a smaller rate so the pretrained weights are not damaged.")

# ------------------------------------------------------------ 4 experiment 1
c = runs["custom_cnn"]
H1("4. Experiment 1 — Baseline results")
table([["Custom CNN", "Accuracy", "Macro-F1", "CROP precision", "CROP recall"]] +
      [[n, pct(c[k]["accuracy"]), pct(c[k]["macro_f1"]), pct(c[k]["CROP"]["precision"]), pct(c[k]["CROP"]["recall"])]
       for n, k in [("Validation", "val"), ("Test", "test")]], widths=[1.4, 1.1, 1.1, 1.3, 1.2])
P(f"The baseline is better than always saying WEED ({pct(always_weed)}), but it finds only "
  f"{c['test']['CROP']['recall']:.0%} of the crop plants. For a farmer this is the costly mistake: a crop called "
  f"WEED could be removed. Training loss falls steadily from {c['history']['train_loss'][0]:.2f} to "
  f"{c['history']['train_loss'][-1]:.2f}, but validation loss jumps between epochs (Figure 7). The best epoch "
  f"was {c['best_epoch']} of 12.")

# ------------------------------------------------------------ 5 experiment 2
H1("5. Experiment 2 — Optimizer comparison")
P("Model: EfficientNet-B0. Same split, same starting weights, batch size 32 and 12 epochs. Only the "
  "optimizer and its learning rate change.")
opt = [("SGD", "effnet_sgd", "0.01", "—"), ("SGD + momentum", "effnet_momentum", "0.01", "momentum 0.9"),
       ("Adam", "effnet_adam", "0.0003", "betas 0.9, 0.999")]
table([["Optimizer", "Learning rate", "Extra setting", "Batch", "Epochs"]] +
      [[n, lr, extra, 32, 12] for n, _, lr, extra in opt], widths=[1.6, 1.2, 1.7, .7, .7])
figure(RES / "optimizers.png", "Figure 4. Optimizers: training loss, validation loss and validation macro-F1", 6.5)
table([["Optimizer", "Epoch reaching 95% val F1", "Best val F1 (epoch)", "Last val loss", "Test accuracy",
        "Test macro-F1"]] +
      [[n, first_epoch_over(k, 0.95), f"{pct(runs[k]['val']['macro_f1'])} ({runs[k]['best_epoch']})",
        f"{runs[k]['history']['val_loss'][-1]:.3f}", pct(runs[k]["test"]["accuracy"]),
        pct(runs[k]["test"]["macro_f1"])] for n, k, _, _ in opt], widths=[1.3, 1.1, 1.25, .8, .9, .9], size=9)
H2("Discussion")
bullets([
    f"Convergence speed: momentum and Adam pass 95% validation F1 in epoch {first_epoch_over('effnet_momentum', .95)} "
    f"and {first_epoch_over('effnet_adam', .95)}. Plain SGD needs {first_epoch_over('effnet_sgd', .95)} epochs.",
    "Influence of momentum: SGD with momentum keeps a running average of past gradients. Steps in the same "
    "direction add up and zig-zags cancel, so with the same learning rate it moves much faster than plain SGD.",
    "Adam also keeps momentum and in addition scales the step of every weight separately using the size of "
    "its recent gradients. This is why it works well with a much smaller learning rate.",
    "Stability: plain SGD gives the smoothest curves. Momentum and Adam are faster but their validation loss "
    "goes up and down once the training loss is almost zero; Adam shows the largest jumps.",
    f"Final performance: Adam has the best validation score; momentum is a little higher on the test set "
    f"({errors('effnet_momentum')} wrong against {errors('effnet_adam')}). The gap is only a few images, so we "
    "cannot say one is clearly better. We chose using validation, not test."])

# ------------------------------------------------------------ 6 experiment 3
H1("6. Experiment 3 — GPU versus CPU")
P(f"The same work was timed on both devices: EfficientNet-B0, input 224 x 224, batch size 32, "
  f"{dev['steps']} training steps with Adam (after 2 warm-up steps that are not counted). The images were "
  "already in memory, so only the model calculation is timed.")
table([["Device", "Hardware", f"Time for {dev['steps']} steps", "Images per second"],
       ["CPU", f"{dev['cpu_name']} ({dev['cpu_threads']} threads)", f"{dev['cpu_seconds']:.2f} s",
        f"{dev['steps'] * 32 / dev['cpu_seconds']:.1f}"],
       ["GPU", f"NVIDIA {dev['gpu_name']}", f"{dev['gpu_seconds']:.2f} s",
        f"{dev['steps'] * 32 / dev['gpu_seconds']:.1f}"]], widths=[.8, 2.9, 1.4, 1.3])
P(f"Speedup = CPU time / GPU time = {dev['cpu_seconds']:.2f} / {dev['gpu_seconds']:.2f} = "
  f"{dev['speedup']:.1f} times.").runs[0].bold = True
figure(RES / "cpu_vs_gpu.png", "Figure 5. Time for the same training work", 3.4)
with open(RES / "gpu_log.csv") as f:
    log = list(csv.DictReader(f))
mean_util = sum(int(r["gpu_util_percent"]) for r in log) / len(log)
peak_mem = max(int(r["memory_mb"]) for r in log)
H2("Proof that training really used the GPU")
P(f"During all five training runs we asked nvidia-smi every 2 seconds ({len(log)} readings). Average GPU use "
  f"was {mean_util:.0f}% and memory use reached {peak_mem:,} MB. The log below was printed during training: "
  "GPU 0 is busy and the process python3 holds its memory.")
figure(RES / "gpu_usage.png", "Figure 6a. GPU use and memory during training", 6.0)
figure(SHOTS / "gpu_proof.jpg", "Figure 6b. Screenshot of the Kaggle log (nvidia-smi during training)", 5.2)
P("Why is the GPU faster? Training is mostly the same simple multiply-add repeated billions of times. A CPU "
  "has a few strong cores, while a GPU has thousands of small cores that do these in parallel and has very "
  "fast memory. Limits: copying data to the GPU takes time, and for very small models or batches the "
  "advantage is smaller. Our CPU is the one Kaggle provides, so a faster desktop CPU would give a smaller speedup.")

# ------------------------------------------------------------ 7 experiment 4
e = runs["effnet_adam"]
H1("7. Experiment 4 — Architecture comparison")
figure(RES / "architectures.png", "Figure 7. Custom CNN against EfficientNet-B0", 6.5)
table([["Measure (both trained with Adam)", "Custom CNN", "EfficientNet-B0"],
       ["Trainable parameters", f"{c['trainable_params']:,}", f"{e['trainable_params']:,}"],
       ["Multiply-adds per image", f"{m_c['macs'] / 1e9:.2f} billion", f"{m_e['macs'] / 1e9:.2f} billion"],
       ["Training time, 12 epochs", f"{c['seconds']:.0f} s", f"{e['seconds']:.0f} s"],
       ["Peak GPU memory", f"{c['peak_gpu_memory_mb']:.0f} MB", f"{e['peak_gpu_memory_mb']:.0f} MB"],
       ["Test accuracy", pct(c["test"]["accuracy"]), pct(e["test"]["accuracy"])],
       ["Test macro-F1", pct(c["test"]["macro_f1"]), pct(e["test"]["macro_f1"])],
       ["CROP recall", pct(c["test"]["CROP"]["recall"]), pct(e["test"]["CROP"]["recall"])],
       ["WEED recall", pct(c["test"]["WEED"]["recall"]), pct(e["test"]["WEED"]["recall"])],
       ["Wrong test images", errors("custom_cnn"), errors("effnet_adam")]], widths=[2.6, 1.6, 1.6])
bullets([
    f"Computational complexity: the custom CNN has about {m_e['total_params'] / m_c['total_params']:.0f} times "
    f"fewer parameters but needs about {m_c['macs'] / m_e['macs']:.1f} times more multiply-adds, because its "
    "normal convolutions run on large images. EfficientNet shrinks the image early and uses depthwise "
    "convolutions. So few parameters does not mean cheap calculation.",
    "Custom CNN strengths: very small file, easy to explain, no pretrained weights. Limits: learns from only "
    f"{data['split']['train']['total']:,} images, unstable validation curve, misses many crops.",
    "EfficientNet-B0 strengths: transfer learning gives high accuracy from the first epoch. Limits: more "
    "complex, larger file (about 16 MB), depends on ImageNet weights.",
    f"Choice: EfficientNet-B0 is better suited. It makes {errors('effnet_adam')} test mistakes instead of "
    f"{errors('custom_cnn')}, at almost the same training time. Part of this gain comes from pretraining, not "
    "only from the architecture."])

# ------------------------------------------------------------ 8 experiment 5
H1("8. Experiment 5 — Generalisation and evaluation")
figure(RES / "train_vs_val.png", "Figure 8. Training and validation loss of all five runs", 6.5)
h = lambda k, key: runs[k]["history"][key]
bullets([
    f"Custom CNN: training loss {h('custom_cnn', 'train_loss')[-1]:.3f}, validation loss "
    f"{h('custom_cnn', 'val_loss')[-1]:.3f} at the end. The gap and the jumps show mild overfitting; the "
    "training loss is still falling, so the small model had also not finished learning.",
    f"EfficientNet-B0 with Adam: validation loss is lowest ({min(h('effnet_adam', 'val_loss')):.3f}) in epoch "
    f"{h('effnet_adam', 'val_loss').index(min(h('effnet_adam', 'val_loss'))) + 1}, then rises to "
    f"{h('effnet_adam', 'val_loss')[-1]:.3f} while training loss falls to {h('effnet_adam', 'train_loss')[-1]:.3f}. "
    "This is overfitting. Keeping the best epoch protects against it.",
    f"Plain SGD: validation loss is still slowly improving or flat at the end ({h('effnet_sgd', 'val_loss')[-1]:.3f}). "
    "It is the slowest learner here.",
    "No model shows strong underfitting: every training loss goes well below its starting value."])
table([["Test results", "Accuracy", "Macro-F1", "CROP P / R / F1", "WEED P / R / F1", "Wrong"]] +
      [[n, pct(runs[k]["test"]["accuracy"]), pct(runs[k]["test"]["macro_f1"])] +
       [" / ".join(f"{100 * runs[k]['test'][cl][m]:.1f}" for m in ("precision", "recall", "f1"))
        for cl in ("CROP", "WEED")] + [errors(k)]
       for n, k in [("Custom CNN", "custom_cnn"), ("Eff. SGD", "effnet_sgd"),
                    ("Eff. momentum", "effnet_momentum"), ("Eff. Adam", "effnet_adam"),
                    ("Eff. Adam + aug.", "effnet_augmented")]], widths=[1.35, .8, .8, 1.35, 1.35, .55], size=9)
figure(RES / "confusion_matrices.png", "Figure 9. Test confusion matrices", 6.3)
species = R["best_per_species"]
bad = ", ".join(f"{n} {v['wrong']} of {v['test_images']}"
                for n, v in sorted(species.items(), key=lambda kv: -kv[1]["wrong"]) if v["wrong"])
P(f"The final model makes {errors(best)} mistakes on {data['split']['test']['total']} test images. By species: "
  f"{bad}. All other species have no mistakes. Most errors are crops called WEED, mainly young sugar beet "
  "with narrow leaves, which can look like some weed seedlings.")
figure(RES / "wrong_examples.png", "Figure 10. Wrong predictions of the final model", 5.8)

# ------------------------------------------------------------ 9 improvement
a = runs["effnet_augmented"]
H1("9. Proposed improvement — data augmentation")
P("Problem seen: the EfficientNet model overfits (training loss near zero while validation loss rises).")
P("Idea (hypothesis): a seedling seen from above has no fixed direction. If we flip, rotate, crop and slightly "
  "re-light the training photos, the model sees more variety and should generalise better.")
P("Controlled test: model, pretrained weights, split, optimizer (Adam, 0.0003), batch size and epochs are the "
  "same. The only change is augmentation of the training images.")
figure(RES / "augmentation.png", "Figure 11. Original training images and augmented versions", 6.0)
figure(RES / "improvement.png", "Figure 12. With and without augmentation", 6.5)


def change(x, y):
    return f"{100 * (y - x):+.2f} points"


table([["Measure", "Without", "With augmentation", "Change"]] +
      [[n, pct(x), pct(y), change(x, y)] for n, x, y in [
          ("Validation macro-F1", e["val"]["macro_f1"], a["val"]["macro_f1"]),
          ("Test accuracy", e["test"]["accuracy"], a["test"]["accuracy"]),
          ("Test macro-F1", e["test"]["macro_f1"], a["test"]["macro_f1"]),
          ("Test CROP recall", e["test"]["CROP"]["recall"], a["test"]["CROP"]["recall"])]] +
      [["Wrong test images", errors("effnet_adam"), errors("effnet_augmented"),
        errors("effnet_augmented") - errors("effnet_adam")],
       ["Last-epoch validation loss", f"{e['history']['val_loss'][-1]:.3f}", f"{a['history']['val_loss'][-1]:.3f}",
        f"{a['history']['val_loss'][-1] - e['history']['val_loss'][-1]:+.3f}"]], widths=[2.2, 1.1, 1.5, 1.2])
P(f"Result: augmentation helped a little. The final validation loss is clearly lower, so there is less "
  f"overfitting, and test mistakes fell from {errors('effnet_adam')} to {errors('effnet_augmented')}. But the "
  f"gain on validation is very small ({errors('effnet_adam', 'val')} against "
  f"{errors('effnet_augmented', 'val')} mistakes), and we ran each setting only once. So this is a positive "
  "sign, not a strong proof. Repeating with several random seeds would be the next step. This model has the "
  "best validation score, so it is the one used in the demo.")

# ------------------------------------------------------------ 10 demo
H1("10. Working demo")
P("The demo is a Streamlit web page (double-click run_demo.bat). The user picks a test photo or uploads one. "
  "The photo goes through exactly the same resize and normalisation as in training, then the saved model "
  "returns CROP or WEED with a confidence. A broken file gives a clear error message.")
t = doc.add_table(rows=2, cols=3)
t.alignment = WD_TABLE_ALIGNMENT.CENTER
from PIL import Image  # noqa: E402
for i, (name, caption) in enumerate([("demo_crop", "(a) Crop, correct"), ("demo_weed", "(b) Weed, correct"),
                                     ("demo_wrong", "(c) Custom CNN, wrong")]):
    cropped = HERE / f"{name}_cropped.png"
    img = Image.open(SHOTS / f"{name}.jpg")
    img.crop((70, 85, 730, 895)).save(cropped)
    t.cell(0, i).paragraphs[0].add_run().add_picture(str(cropped), width=Inches(2.1))
    t.cell(1, i).text = caption
    t.cell(1, i).paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
c_cap = doc.add_paragraph()
c_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = c_cap.add_run("Figure 13. Real screenshots of the demo")
run.italic, run.font.size = True, Pt(9)

# ------------------------------------------------------------ 11 conclusion
H1("11. Conclusion")
bullets([f"EfficientNet-B0 is clearly better than our small CNN for this task "
         f"({pct(e['test']['macro_f1'])} against {pct(c['test']['macro_f1'])} test macro-F1).",
         "Momentum and Adam train much faster than plain SGD.",
         f"The GPU did the same training work {dev['speedup']:.1f} times faster than the CPU.",
         f"Augmentation reduced overfitting and gave the final model: {pct(b['accuracy'])} accuracy, "
         f"{pct(b['macro_f1'])} macro-F1.",
         "Limits: lab photos only, possible near-copies between parts, one run per setting. The model also "
         "answers for pictures that are not seedlings. It is a study project, not a farming tool."])
H2("References")
for ref in ["T. M. Giselsson et al., “A Public Image Database for Benchmark of Plant Seedling Classification "
            "Algorithms,” arXiv:1711.05458, 2017.",
            "M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” "
            "ICML, 2019.",
            "D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” ICLR, 2015.",
            "PyTorch and torchvision documentation, https://pytorch.org"]:
    doc.add_paragraph(ref, style="List Number")

doc.save(ROOT / "Weed_vs_Crop_Report.docx")
print("saved")
