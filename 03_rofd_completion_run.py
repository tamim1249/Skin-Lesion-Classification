# ============================================================================
# RoFD research code
# Source: uploaded notebook cell 9
# Purpose: RoFD-final completion run and missing ablations
# NOTE: This file preserves the original experiment code; see repository
# README.md for the intended Kaggle execution order and runtime requirements.
# ============================================================================
# =====================================================================================================
# RoFD-final  -- LAST RUN (ONE Kaggle cell, ~2.5 h): only what is still missing for the proposed model
#   1) RoFD full model, seed 44  -> all figures, tables, saved predictions (needed later for baseline tests)
#   2) RoFD-noLPFT ablation, seed 42 (the earlier session was cut during its evaluation)
#   All other runs (RoFD s42/s43, noMeta, noFOV, noFASM, noTSM) are already done; their logged metrics are built in,
#   so at the end you get the full 3-seed table, the complete ablation table and all figures automatically.
# FIRST set GPU_HOURS_LEFT in section 1 to your remaining Kaggle GPU quota (needs >= 3 h).
# Kaggle: GPU T4 x2, Internet ON, inputs: kmader/skin-cancer-mnist-ham10000 +
#         salviohexia/isic-2019-skin-lesion-images-for-classification.
# Use "Save Version -> Save & Run All" (NOT the interactive session: its files are lost if it disconnects).
# =====================================================================================================
# ============================ 1. CONFIG (identical in the proposed and baseline scripts) ============================
import os

SEED = 42                         # split seed (fixed: the split must never change)
SEEDS = [42, 43, 44]              # training seeds: every model is trained 3 times -> mean ± std
CUR_SEED = SEED
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]          # HAM10000 dx codes (label order)
NUM_CLASSES = len(CLASSES)
ISIC2HAM = {"AK": "akiec", "BCC": "bcc", "BKL": "bkl", "DF": "df", "MEL": "mel", "NV": "nv", "VASC": "vasc"}
# SCC and UNK exist only in ISIC 2019 -> excluded from the external set

# ---- paths: auto-detected on Kaggle. On a local PC set INPUT_ROOT / WORK, or HAM_ROOT / ISIC_ROOT directly.
INPUT_ROOT = "/kaggle/input" if os.path.exists("/kaggle/input") else "./input"
WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "./working"
HAM_ROOT = None      # folder that contains HAM10000_metadata.csv (None = search INPUT_ROOT)
ISIC_ROOT = None     # folder that contains ISIC_2019_Training_GroundTruth.csv (None = search INPUT_ROOT)
CACHE_DIR = f"{WORK}/cache_fov288"   # preprocessed images (FOV crop + hair removal + Shades-of-Gray), shorter side 288 px
CACHE_DIR_NOFOV = f"{WORK}/cache_288"   # only built if the no-FOV-crop ablation runs
OUT = f"{WORK}/outputs"           # all figures, tables, predictions, results_summary.json
CKPT_DIR = f"{WORK}/checkpoints"

# ---- data split (lesion-level, stratified by class) -- MUST be identical in both notebooks
SPLIT = (0.70, 0.15, 0.15)        # train / val / test, by lesion groups
CACHE_SHORT_SIDE = 288
IMG_SIZE = 224
EVAL_RESIZE = 256

# ---- training (same for proposed and baselines)
EPOCHS = 50                       # maximum epochs (early stopping usually ends sooner)
SCHED_EPOCHS = 25                 # cosine LR reaches its floor here, so the model gets a low-LR phase before early stopping
PATIENCE = 6                      # early stopping on the validation selection score (balanced accuracy + macro-F1)
BATCH_SIZE = 32
NUM_WORKERS = 4
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
EMA_DECAY = 0.999
LABEL_SMOOTHING = 0.1
LA_TAU = 1.0                      # logit-adjusted cross-entropy strength (0 = plain CE)
DROPOUT = 0.3
DROP_PATH = 0.1                   # stochastic depth in the backbones (regularisation)
MIX_PROB = 0.5                    # share of training batches mixed with Mixup
MIX_ALPHA = 0.4
BETA_GRID = [i / 10 for i in range(11)]   # post-hoc prior correction, tuned on validation only
AMP = True
USE_DATAPARALLEL = True           # uses both T4 GPUs if available
RESUME = True                     # continue from the last checkpoint if the session restarted
GPU_HOURS_LEFT = 30.0             # <<< SET THIS: Kaggle -> Settings/Quota shows the GPU hours you have left this week
SESSION_BUDGET_HOURS = min(11.3, GPU_HOURS_LEFT - 0.5)   # no run is started that would not finish inside the session / your quota
assert SESSION_BUDGET_HOURS > 1.5, "Not enough Kaggle GPU quota left for even one run - wait for the weekly reset"
CONS_START, CONS_RAMP = 3, 5      # consistency loss starts at this epoch and ramps up over this many epochs

# ---- bad-run guard: stops a run early when results go bad (saves GPU quota)
GUARD = dict(
    check_epoch=5,               # by this epoch ...
    min_balacc_at_check=0.45,    # ... validation balanced accuracy must reach at least this (chance = 0.143)
    plateau_epochs=8,            # no gain > plateau_delta for this many epochs ...
    plateau_delta=0.005,
    target_balacc=0.65,          # ... while still below this -> stop
    overfit_gap=0.25,            # train bal-acc minus val bal-acc above this ...
    overfit_epochs=4,            # ... while val loss rises this many epochs in a row -> stop
    collapse_epochs=3,           # after check_epoch: >=2 classes with zero recall, or one class gets
    collapse_max_share=0.95,     #   more than 95% of predictions, for this many epochs -> stop
)

# ---- statistics
N_BOOT = 1000                     # bootstrap resamples (resampling whole lesions)
ECE_BINS = 15
SELECTIVE_COVERAGES = [1.0, 0.9, 0.8, 0.7]   # selective prediction: accuracy when the least confident cases go to a dermatologist
# ============================ 1b. CONFIG: RoFD-final ============================
RUN_NAME = "RoFD-final"
VIT_NAME = "vit_base_patch14_dinov2.lvd142m"     # DINOv2 ViT-B/14 foundation backbone
LP_EPOCHS = 3                                     # LP-FT stage 1: linear probe (backbone frozen)
LR_LP = 1e-3
LR_BASE = 3e-5                                    # LP-FT stage 2: full fine-tuning, top block LR
LLRD = 0.75                                       # layer-wise LR decay towards the input
LR_HEAD = 1e-4
FASM_RATIO = 0.05                                 # light Fourier Amplitude Style Mixing
FASM_PROB = 0.5
CONS_LAMBDA = 0.2
TSM_BLOCKS = [2, 3, 4]                            # Token-Statistics Mixing
TSM_PROB = 0.5
TSM_ALPHA = 0.1
META_DIM_HIDDEN = 256                             # clinical metadata branch (age, sex, anatomical site)
META_DROP_PROP = 0.1                              # each metadata property randomly set missing in training
META_DROP_ALL = 0.2                               # whole metadata vector dropped in training (robustness)
TTA = True                                        # evaluation: identity / h-flip / v-flip / h+v-flip
EM_ITERS = 200                                    # site-wise label-shift adaptation

# Full model trained with every seed; ablations with ABL_SEEDS (GPU budget). Order = priority.
VARIANTS = {
    "RoFD":          dict(fasm=True,  tsm=True,  lpft=True,  meta=True,  fov=True),
    "RoFD-noMeta":   dict(fasm=True,  tsm=True,  lpft=True,  meta=False, fov=True),
    "RoFD-noFOV":    dict(fasm=True,  tsm=True,  lpft=True,  meta=True,  fov=False),
    "RoFD-noFASM":   dict(fasm=False, tsm=True,  lpft=True,  meta=True,  fov=True),
    "RoFD-noTSM":    dict(fasm=True,  tsm=False, lpft=True,  meta=True,  fov=True),
    "RoFD-noLPFT":   dict(fasm=True,  tsm=True,  lpft=False, meta=True,  fov=True),
}
ABL_SEEDS = [42]          # all ablations were trained with seed 42
RUN_ABLATION = True
# ---- what is STILL missing (everything else finished in the earlier sessions; their logged metrics are below)
FULL_SEEDS_TO_RUN = [44]          # 3rd seed of the full model (also gives all figures + saved predictions for later tests)
ABL_TO_RUN = ["RoFD-noLPFT"]      # the only ablation without final results (session was cut during its evaluation)

# Real metrics copied from the earlier Kaggle logs (same code, same split hash b569220f0dce4a0c).
def _m(ba, f1, auc, acc=None, **kw):
    d = {"balanced_accuracy": ba, "macro_f1": f1, "macro_auroc": auc}
    if acc is not None: d["accuracy"] = acc
    d.update(kw); return d
PREV_LOGGED = {
    "RoFD_s42": {"test": _m(0.7598, 0.7245, 0.9548, 0.8272, macro_auprc=0.7926, mcc=0.6804, cohen_kappa=0.6790, melanoma_sensitivity=0.6564,
                             melanoma_specificity=0.9282, ece=0.0407, aurc=0.0975, **{"acc@80": 0.9000, "balacc@80": 0.8497}),
                 "external": _m(0.5532, 0.4576, 0.8715, 0.6286, macro_auprc=0.5078, mcc=0.4978, cohen_kappa=0.4960, melanoma_sensitivity=0.5747,
                                 melanoma_specificity=0.9034, ece=0.1541, aurc=0.2499, **{"acc@80": 0.6892, "balacc@80": 0.6031}),
                 "external_labelshift": _m(0.5720, 0.4365, float("nan"), 0.5709),
                 "external_by_source": {"BCN": {"n": 11982, "balanced_accuracy": 0.5565, "macro_f1": 0.4675, "macro_auroc": 0.8715},
                                        "MSK": {"n": 819, "balanced_accuracy": 0.4790, "macro_f1": 0.2274, "macro_auroc": 0.7780},
                                        "unknown": {"n": 2084, "balanced_accuracy": 0.6292, "macro_f1": 0.2713, "macro_auroc": 0.8476}}},
    "RoFD_s43": {"test": _m(0.7490, 0.7236, 0.9625), "external": _m(0.5188, 0.4630, 0.8789, 0.6429),
                 "external_labelshift": _m(0.5493, 0.4782, float("nan"), 0.6350)},
    "RoFD-noMeta_s42": {"test": _m(0.7448, 0.7229, 0.9633), "external": _m(0.5134, 0.4503, 0.8649, 0.6245),
                        "external_labelshift": _m(0.5457, 0.4558, float("nan"), 0.6057)},
    "RoFD-noFOV_s42":  {"test": _m(0.7503, 0.7425, 0.9677), "external": _m(0.4857, 0.4464, 0.8759, 0.6311),
                        "external_labelshift": _m(0.5164, 0.4590, float("nan"), 0.6177)},
    "RoFD-noFASM_s42": {"test": _m(0.7251, 0.6951, 0.9672), "external": _m(0.5049, 0.4587, 0.8892, 0.6284),
                        "external_labelshift": _m(0.5140, 0.4507, float("nan"), 0.5741)},
    "RoFD-noTSM_s42":  {"test": _m(0.7691, 0.7312, 0.9395), "external": _m(0.5531, 0.4506, 0.8608, 0.6189),
                        "external_labelshift": _m(0.5678, 0.4298, float("nan"), 0.5626)},
}
# ============================ 2. IMPORTS & OUTPUT FOLDERS ============================
import sys, json, time, math, random, hashlib, shutil, copy, warnings, collections, platform
from multiprocessing import Pool
import numpy as np
import pandas as pd
import cv2
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, cohen_kappa_score, matthews_corrcoef,
                             confusion_matrix, roc_curve, precision_recall_curve, auc)
from sklearn.preprocessing import label_binarize
try:
    from IPython.display import display
except Exception:
    display = print
warnings.filterwarnings("ignore")
cv2.setNumThreads(0)
random.seed(SEED); np.random.seed(SEED)
for d in [OUT, f"{OUT}/figures", f"{OUT}/tables", f"{OUT}/predictions", CACHE_DIR, CKPT_DIR]:
    os.makedirs(d, exist_ok=True)
T_START = time.time()
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
sns.set_theme(style="whitegrid", context="paper")
CLASS_COLORS = dict(zip(CLASSES, sns.color_palette("tab10", NUM_CLASSES)))

def savefig(name):
    path = f"{OUT}/figures/{name}.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show(); plt.close("all")
    print("saved:", path)

def savetable(df, name, show=True):
    path = f"{OUT}/tables/{name}.csv"
    df.to_csv(path, index=True)
    if show:
        print(f"\n### {name}"); display(df)
    return path

def hours_used():
    return (time.time() - T_START) / 3600

print("Python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__, "| cv2", cv2.__version__)
print("Outputs ->", OUT)
# ============================ 3. LOAD DATA (HAM10000 main + ISIC 2019 non-HAM external) ============================
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def find_file(root, name):
    for dp, dn, fn in os.walk(root):
        dn.sort()
        if name in fn:
            return os.path.join(dp, name)
    return None

def index_images(root):
    """image name (no extension) -> one file path. Sorted, so the choice is the same on every machine."""
    paths = []
    for dp, dn, fn in os.walk(root):
        for f in fn:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                paths.append(os.path.join(dp, f))
    idx = {}
    for p in sorted(paths):
        idx.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    return idx, len(paths)

ham_meta_path = find_file(HAM_ROOT or INPUT_ROOT, "HAM10000_metadata.csv")
isic_gt_path = find_file(ISIC_ROOT or INPUT_ROOT, "ISIC_2019_Training_GroundTruth.csv")
assert ham_meta_path, "HAM10000_metadata.csv not found. Attach kmader/skin-cancer-mnist-ham10000 or set HAM_ROOT."
assert isic_gt_path, "ISIC_2019_Training_GroundTruth.csv not found. Attach the ISIC 2019 dataset or set ISIC_ROOT."
HAM_ROOT = os.path.dirname(ham_meta_path)
ISIC_ROOT = os.path.dirname(isic_gt_path)
print("HAM10000 root :", HAM_ROOT)
print("ISIC 2019 root:", ISIC_ROOT)

# ---- HAM10000
ham_idx, n_ham_files = index_images(HAM_ROOT)
ham = pd.read_csv(ham_meta_path)
ham["image_id"] = ham["image_id"].astype(str)
ham["path"] = ham["image_id"].map(ham_idx)
assert ham["path"].notna().all(), f"{ham['path'].isna().sum()} HAM images have no file"
ham["label"] = ham["dx"].map({c: i for i, c in enumerate(CLASSES)}).astype(int)
print(f"HAM10000: {len(ham)} images ({n_ham_files} files incl. duplicate folders), {ham.lesion_id.nunique()} lesions")

# ---- ISIC 2019 -> external set = images NOT in HAM10000, classes shared with HAM10000
isic_idx, _ = index_images(ISIC_ROOT)
gt = pd.read_csv(isic_gt_path)
gt["image"] = gt["image"].astype(str)
cls_cols = [c for c in ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"] if c in gt.columns]
gt["isic_label"] = gt[cls_cols].idxmax(axis=1)
meta_path = find_file(ISIC_ROOT, "ISIC_2019_Training_Metadata.csv")
if meta_path:
    gt = gt.merge(pd.read_csv(meta_path), on="image", how="left")
else:
    gt["lesion_id"] = np.nan
for c_ in ["age_approx", "sex", "anatom_site_general"]:
    if c_ not in gt.columns: gt[c_] = np.nan
in_ham = gt["image"].isin(set(ham["image_id"])) | gt["lesion_id"].astype(str).str.startswith("HAM")
ext = gt[~in_ham & gt["isic_label"].isin(ISIC2HAM.keys())].copy()
ext["dx"] = ext["isic_label"].map(ISIC2HAM)
ext["label"] = ext["dx"].map({c: i for i, c in enumerate(CLASSES)}).astype(int)
ext["image_id"] = ext["image"]
ext["path"] = ext["image_id"].map(isic_idx)
ext["group"] = ext["lesion_id"].fillna(ext["image_id"]).astype(str)   # images without lesion_id = own group
ext["source"] = ext["lesion_id"].astype(str).str.extract(r"^([A-Za-z]+)")[0].replace("nan", "unknown").fillna("unknown")
n_missing = int(ext["path"].isna().sum())
if n_missing:
    print(f"WARNING: {n_missing} external images have no file and are dropped")
    ext = ext[ext["path"].notna()].copy()
ext = ext.reset_index(drop=True)
print(f"ISIC 2019: {len(gt)} rows | in HAM10000 (removed): {int(in_ham.sum())} | "
      f"SCC/UNK (removed): {int((~in_ham & ~gt['isic_label'].isin(ISIC2HAM.keys())).sum())} | external kept: {len(ext)}")
print("External sources:", ext["source"].value_counts().to_dict())

# ---- clinical metadata (age, sex, anatomical site) mapped to one shared vocabulary for both datasets
SITES = ["head_neck", "upper_extremity", "lower_extremity", "torso", "palms_soles", "oral_genital"]
HAM_SITE = {"scalp": "head_neck", "face": "head_neck", "ear": "head_neck", "neck": "head_neck",
            "upper extremity": "upper_extremity", "hand": "upper_extremity",
            "lower extremity": "lower_extremity", "foot": "lower_extremity",
            "back": "torso", "trunk": "torso", "abdomen": "torso", "chest": "torso",
            "acral": "palms_soles", "genital": "oral_genital"}
ISIC_SITE = {"head/neck": "head_neck", "upper extremity": "upper_extremity", "lower extremity": "lower_extremity",
             "anterior torso": "torso", "posterior torso": "torso", "lateral torso": "torso",
             "palms/soles": "palms_soles", "oral/genital": "oral_genital"}
META_DIM = 1 + 1 + 2 + len(SITES)          # age, age-missing flag, sex one-hot, site one-hot (all zero = missing)

def meta_matrix(age, sex, site):
    a = pd.to_numeric(pd.Series(age), errors="coerce").values
    M = np.zeros((len(a), META_DIM), dtype=np.float32)
    M[:, 0] = np.where(np.isnan(a), 0.0, a / 100.0); M[:, 1] = np.isnan(a).astype(np.float32)
    sx = pd.Series(sex).astype(str).str.lower().values
    M[:, 2] = (sx == "male"); M[:, 3] = (sx == "female")
    for i, s_ in enumerate(pd.Series(site).values):
        if isinstance(s_, str) and s_ in SITES:
            M[i, 4 + SITES.index(s_)] = 1.0
    return M

ham["site"] = ham["localization"].map(HAM_SITE)
ext["site"] = ext["anatom_site_general"].map(ISIC_SITE)
HAM_META = meta_matrix(ham["age"], ham["sex"], ham["site"])
EXT_META = meta_matrix(ext["age_approx"], ext["sex"], ext["site"])
ham["meta_idx"] = np.arange(len(ham)); ext["meta_idx"] = np.arange(len(ext))
ham["is_ext"] = 0; ext["is_ext"] = 1
print(f"metadata: {META_DIM} features | HAM site missing {np.mean(ham['site'].isna()):.1%}, external site missing {np.mean(ext['site'].isna()):.1%}")
# ============================ 4. LESION-LEVEL SPLIT (identical on every machine) ============================
def file_md5(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()

print("Hashing HAM10000 files to find byte-identical images with different IDs ...")
with Pool(NUM_WORKERS) as pool:
    ham["md5"] = pool.map(file_md5, ham["path"].tolist(), chunksize=64)

# union-find: lesions that share an identical image file are put in the same group
parent = {l: l for l in sorted(ham["lesion_id"].unique())}
def find_root(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
dup_pairs = []
for h, g in ham.groupby("md5"):
    if len(g) > 1:
        dup_pairs.append(sorted(g["image_id"].tolist()))
        les = sorted(g["lesion_id"].unique())
        for l in les[1:]:
            a, b = find_root(les[0]), find_root(l)
            if a != b:
                parent[max(a, b)] = min(a, b)
ham["group"] = ham["lesion_id"].map(find_root)
print(f"Identical-file groups: {len(dup_pairs)} {dup_pairs[:5]} | lesion groups after merge: {ham['group'].nunique()}")

# stratified split of lesion groups (each group has one class), deterministic
grp = (ham.groupby("group").agg(dx=("dx", lambda s: s.mode().iloc[0]), n=("image_id", "size"))
          .reset_index().sort_values("group").reset_index(drop=True))
rng = np.random.default_rng(SEED)
assign = {}
for c in CLASSES:
    g = grp.loc[grp["dx"] == c, "group"].tolist()
    g = [g[i] for i in rng.permutation(len(g))]
    n_te = int(round(SPLIT[2] * len(g))); n_va = int(round(SPLIT[1] * len(g)))
    for x in g[:n_te]: assign[x] = "test"
    for x in g[n_te:n_te + n_va]: assign[x] = "val"
    for x in g[n_te + n_va:]: assign[x] = "train"
ham["split"] = ham["group"].map(assign)
assert ham.groupby("group")["split"].nunique().max() == 1, "a lesion group spans two splits"
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not set(ham.loc[ham.split == a, "lesion_id"]) & set(ham.loc[ham.split == b, "lesion_id"])
assert not set(ham.loc[ham.split == "test", "md5"]) & set(ham.loc[ham.split != "test", "md5"])

SPLIT_HASH = hashlib.sha256("\n".join(f"{i}:{s}" for i, s in sorted(zip(ham["image_id"], ham["split"]))).encode()).hexdigest()[:16]
print("\n" + "*" * 60 + f"\nSPLIT HASH: {SPLIT_HASH}   (must be the same in both notebooks)\n" + "*" * 60)
ham[["image_id", "lesion_id", "group", "dx", "split"]].to_csv(f"{OUT}/tables/split_ham10000.csv", index=False)
ext[["image_id", "lesion_id", "group", "dx", "source"]].to_csv(f"{OUT}/tables/external_isic2019_nonham.csv", index=False)

train_df = ham[ham.split == "train"].reset_index(drop=True)
val_df = ham[ham.split == "val"].reset_index(drop=True)
test_df = ham[ham.split == "test"].reset_index(drop=True)

rows = []
for c in CLASSES:
    r = {"class": c}
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df), ("external", ext)]:
        r[f"{name}_images"] = int((d.dx == c).sum())
        r[f"{name}_lesions"] = int(d.loc[d.dx == c, "group"].nunique())
    rows.append(r)
split_table = pd.DataFrame(rows).set_index("class")
split_table.loc["total"] = split_table.sum()
savetable(split_table, "T1_dataset_split")

fig, ax = plt.subplots(figsize=(9, 4))
plot_df = split_table.drop("total")[[f"{s}_images" for s in ["train", "val", "test", "external"]]]
plot_df.columns = ["Train", "Validation", "Test", "External (ISIC 2019 non-HAM)"]
plot_df.plot(kind="bar", ax=ax, logy=True, width=0.8)
ax.set_ylabel("Images (log scale)"); ax.set_xlabel(""); ax.set_title("Class distribution per split")
plt.xticks(rotation=0)
savefig("F01_class_distribution")
# ============================ 5. PREPROCESSING + CACHE (FOV crop -> resize -> hair removal -> Shades-of-Gray) ============================
def fov_crop(img):
    """Dermoscope field-of-view crop (after Gessert et al., ISIC 2019 winner): uncropped images (black circular
    vignette, typical of BCN/MSK) are cropped to the bright field of view; already-cropped images are left as they are."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = (gray > 20).astype(np.uint8)
    if mask.mean() > 0.97:                      # no dark border -> nothing to crop
        return img
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return img
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.stack([xs - cx, ys - cy]))  # ellipse with the same second central moments
    ev = np.sqrt(np.clip(np.linalg.eigvalsh(cov), 1e-6, None))
    r = 2.0 * ev.min() / np.sqrt(2)             # half side of the square inscribed in the smaller ellipse axis
    h, w = gray.shape
    x0, x1 = int(max(0, cx - r)), int(min(w, cx + r)); y0, y1 = int(max(0, cy - r)), int(min(h, cy + r))
    if (x1 - x0) < 0.3 * w or (y1 - y0) < 0.3 * h:
        return img
    inside = gray[y0:y1, x0:x1].mean(); outside = (gray.sum() - gray[y0:y1, x0:x1].sum()) / max(gray.size - (y1 - y0) * (x1 - x0), 1)
    return img[y0:y1, x0:x1] if inside - outside > 25 else img
def resize_short(img, s):
    h, w = img.shape[:2]
    r = s / min(h, w)
    return cv2.resize(img, (int(round(w * r)), int(round(h * r))), interpolation=cv2.INTER_AREA)

HAIR_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))   # sized for a 288-px short side

def remove_hair(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, HAIR_KERNEL)
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA), mask

def shades_of_gray(img, p=6):
    x = img.astype(np.float32)
    e = np.power(np.mean(np.power(x, p), axis=(0, 1)), 1.0 / p)
    e = e / (np.linalg.norm(e) + 1e-6)
    x = x / (e * np.sqrt(3) + 1e-6)
    return np.clip(x, 0, 255).astype(np.uint8)

def preprocess(path, return_steps=False, fov=True):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path}")
    if fov:
        img = fov_crop(img)
    img = resize_short(img, CACHE_SHORT_SIDE)
    hairless, mask = remove_hair(img)
    out = shades_of_gray(hairless)
    return (img, mask, hairless, out) if return_steps else out

def cache_one(job):
    src, dst, fov = job
    if os.path.exists(dst):
        return True
    try:
        cv2.imwrite(dst, preprocess(src, fov=fov), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return True
    except Exception as e:
        print("FAILED:", src, e)
        return False

def build_cache(cache_dir, col, fov):
    for sub in ["ham", "ext"]:
        os.makedirs(f"{cache_dir}/{sub}", exist_ok=True)
    for d, sub in [(ham, "ham"), (ext, "ext")]:
        d[col] = [f"{cache_dir}/{sub}/{i}.jpg" for i in d["image_id"]]
    jobs = [(s, t, fov) for s, t in zip(ham["path"], ham[col])] + [(s, t, fov) for s, t in zip(ext["path"], ext[col])]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"Preprocessing ({'with' if fov else 'without'} FOV crop) {len(todo)} of {len(jobs)} images (rest already cached) ...")
    t0 = time.time(); ok = []
    with Pool(NUM_WORKERS) as pool:
        for k, r in enumerate(pool.imap(cache_one, todo, chunksize=32), 1):
            ok.append(r)
            if k % 3000 == 0:
                print(f"  {k}/{len(todo)}  ({time.time() - t0:.0f}s)")
    print(f"Done in {time.time() - t0:.0f}s | failures: {len(ok) - sum(ok)}")

build_cache(CACHE_DIR, "cpath", fov=True)
for name in ["ham", "ext"]:
    d = globals()[name]
    bad = ~d["cpath"].map(os.path.exists)
    if bad.any():
        print(f"WARNING: dropping {int(bad.sum())} {name} images that failed preprocessing")
        globals()[name] = d[~bad].reset_index(drop=True)
if RUN_ABLATION and any(not VARIANTS[v]["fov"] for v in ABL_TO_RUN):
    build_cache(CACHE_DIR_NOFOV, "cpath_nofov", fov=False)
    for d in (ham, ext):
        miss = ~d["cpath_nofov"].map(os.path.exists)
        if miss.any():
            print(f"WARNING: {int(miss.sum())} images failed without FOV crop - their FOV-cache version is used")
            d.loc[miss, "cpath_nofov"] = d.loc[miss, "cpath"]
train_df = ham[ham.split == "train"].reset_index(drop=True)
val_df = ham[ham.split == "val"].reset_index(drop=True)
test_df = ham[ham.split == "test"].reset_index(drop=True)
print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | external {len(ext)}")

# ---- figure: preprocessing steps, one example per class
ex = test_df.groupby("dx").sample(1, random_state=SEED).set_index("dx").loc[CLASSES]
fig, axes = plt.subplots(len(CLASSES), 4, figsize=(10, 2.4 * len(CLASSES)))
for r, (c, row) in enumerate(ex.iterrows()):
    img, mask, hairless, out = preprocess(row["path"], return_steps=True)
    for k, (im, title) in enumerate([(img, "Original"), (mask, "Hair mask"), (hairless, "Hair removed"), (out, "Shades-of-Gray")]):
        ax = axes[r, k]
        ax.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cmap="gray" if im.ndim == 2 else None)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(title)
        if k == 0: ax.set_ylabel(c.upper(), fontsize=11)
plt.tight_layout()
savefig("F02_preprocessing_steps")

# ---- figure + statistic: FOV crop on external images (dermoscope vignette removed)
smp = ext.sample(min(600, len(ext)), random_state=SEED)
n_crop = sum(fov_crop(cv2.imread(p)).shape != cv2.imread(p).shape for p in smp["path"])
print(f"FOV crop applied to {n_crop}/{len(smp)} sampled external images ({n_crop / len(smp):.0%})")
FOV_STATS = {"external_sample": len(smp), "external_cropped": int(n_crop)}
exs = [p for p in smp["path"] if fov_crop(cv2.imread(p)).shape != cv2.imread(p).shape][:4]
if exs:
    fig, axes = plt.subplots(2, len(exs), figsize=(3 * len(exs), 6), squeeze=False)
    for k, p in enumerate(exs):
        im = cv2.imread(p)
        axes[0, k].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axes[0, k].set_title("External original", fontsize=8)
        axes[1, k].imshow(cv2.cvtColor(fov_crop(im), cv2.COLOR_BGR2RGB)); axes[1, k].set_title("After FOV crop", fontsize=8)
        for a in axes[:, k]: a.axis("off")
    plt.tight_layout(); savefig("F03_fov_crop_examples")
# ============================ 6. METRICS, CALIBRATION, BOOTSTRAP ============================
LABELS = list(range(NUM_CLASSES))

def softmax_np(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def ece_score(prob, y, n_bins=ECE_BINS):
    conf = prob.max(1); pred = prob.argmax(1); acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)

def safe_auc(y, prob, kind="roc"):
    yb = label_binarize(y, classes=LABELS)
    vals = []
    for k in LABELS:
        if 0 < yb[:, k].sum() < len(y):
            vals.append(roc_auc_score(yb[:, k], prob[:, k]) if kind == "roc" else average_precision_score(yb[:, k], prob[:, k]))
    return float(np.mean(vals)) if vals else float("nan")

def full_metrics(y, prob):
    pred = prob.argmax(1)
    yb = label_binarize(y, classes=LABELS)
    mel = CLASSES.index("mel")
    tp = ((pred == mel) & (y == mel)).sum(); fn = ((pred != mel) & (y == mel)).sum()
    tn = ((pred != mel) & (y != mel)).sum(); fp = ((pred == mel) & (y != mel)).sum()
    p = np.clip(prob[np.arange(len(y)), y], 1e-12, 1)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=LABELS, zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", labels=LABELS, zero_division=0),
        "macro_precision": precision_score(y, pred, average="macro", labels=LABELS, zero_division=0),
        "macro_recall": recall_score(y, pred, average="macro", labels=LABELS, zero_division=0),
        "macro_auroc": safe_auc(y, prob, "roc"),
        "macro_auprc": safe_auc(y, prob, "pr"),
        "cohen_kappa": cohen_kappa_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "melanoma_sensitivity": float(tp / max(tp + fn, 1)),
        "melanoma_specificity": float(tn / max(tn + fp, 1)),
        "ece": ece_score(prob, y),
        "nll": float(-np.log(p).mean()),
        "brier": float(((prob - yb) ** 2).sum(1).mean()),
    }

def per_class_table(y, prob):
    pred = prob.argmax(1); yb = label_binarize(y, classes=LABELS); rows = []
    for k, c in enumerate(CLASSES):
        tp = ((pred == k) & (y == k)).sum(); fn = ((pred != k) & (y == k)).sum()
        tn = ((pred != k) & (y != k)).sum(); fp = ((pred == k) & (y != k)).sum()
        has = 0 < yb[:, k].sum() < len(y)
        rows.append({"class": c, "support": int((y == k).sum()),
                     "precision": tp / max(tp + fp, 1), "recall_sensitivity": tp / max(tp + fn, 1),
                     "specificity": tn / max(tn + fp, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                     "auroc": roc_auc_score(yb[:, k], prob[:, k]) if has else np.nan,
                     "auprc": average_precision_score(yb[:, k], prob[:, k]) if has else np.nan})
    return pd.DataFrame(rows).set_index("class")

BOOT_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "mcc", "melanoma_sensitivity"]

def group_bootstrap(y, prob, groups, n_boot=N_BOOT, seed=SEED):
    """95% CI by resampling whole lesions (images of one lesion stay together)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(np.asarray(groups))
    members = [np.where(codes == g)[0] for g in range(len(uniq))]
    pred_all = prob.argmax(1); mel = CLASSES.index("mel"); out = {k: [] for k in BOOT_KEYS}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        yy, pp, pr = y[idx], prob[idx], pred_all[idx]
        out["accuracy"].append((pr == yy).mean())
        out["balanced_accuracy"].append(balanced_accuracy_score(yy, pr))
        out["macro_f1"].append(f1_score(yy, pr, average="macro", labels=LABELS, zero_division=0))
        out["macro_auroc"].append(safe_auc(yy, pp, "roc"))
        out["mcc"].append(matthews_corrcoef(yy, pr))
        m = yy == mel
        out["melanoma_sensitivity"].append((pr[m] == mel).mean() if m.any() else np.nan)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in out.items()}

def metrics_with_ci(y, prob, groups):
    m = full_metrics(y, prob); ci = group_bootstrap(y, prob, groups)
    return m, ci

def fmt_ci(m, ci, keys=None):
    keys = keys or list(m.keys())
    return {k: (f"{m[k]:.4f} [{ci[k][0]:.4f}, {ci[k][1]:.4f}]" if k in ci else f"{m[k]:.4f}") for k in keys}

def save_predictions(tag, split_name, df, logits, prob):
    out = pd.DataFrame({"image_id": df["image_id"].values, "group": df["group"].values,
                        "y_true": df["label"].values, "y_pred": prob.argmax(1)})
    for k, c in enumerate(CLASSES):
        out[f"prob_{c}"] = prob[:, k]
    for k, c in enumerate(CLASSES):
        out[f"logit_{c}"] = logits[:, k]
    path = f"{OUT}/predictions/{tag}_{split_name}.csv"
    out.to_csv(path, index=False)
    return path

# ---- post-hoc prior correction (fixes over-prediction of rare classes caused by logit adjustment)
#      logits_used = logits + beta * log(train prior); beta in [0, 1] is chosen on VALIDATION only.
#      beta = 0 -> fully balanced decision rule; beta = 1 -> standard (prior-weighted) rule.
def selection_score(y, pred):
    return 0.5 * (balanced_accuracy_score(y, pred) + f1_score(y, pred, average="macro", labels=LABELS, zero_division=0))

def adjust_logits(lo, beta):
    return lo + beta * LOG_PRIOR_NP[None, :]

def select_beta(lo, y):
    best = None
    for b in BETA_GRID:
        pred = adjust_logits(lo, b).argmax(1)
        s = selection_score(y, pred)
        if best is None or s > best[1] + 1e-9:
            best = (b, s, balanced_accuracy_score(y, pred), f1_score(y, pred, average="macro", labels=LABELS, zero_division=0))
    return best   # (beta, score, balanced_acc, macro_f1)

# ---- C4 reliability: selective prediction (risk-coverage). Least confident cases are referred to a dermatologist.
def risk_coverage(y, prob):
    conf = prob.max(1); order = np.argsort(-conf); correct = (prob.argmax(1) == y)[order]
    n = len(y); cov = np.arange(1, n + 1) / n
    risk = 1 - np.cumsum(correct) / np.arange(1, n + 1)
    return cov, risk, float(np.mean(risk))          # AURC = mean risk over all coverages (lower is better)

def selective_metrics(y, prob):
    conf = prob.max(1); order = np.argsort(-conf); out = {}
    _, _, aurc = risk_coverage(y, prob); out["aurc"] = aurc
    for c in SELECTIVE_COVERAGES:
        k = max(1, int(round(c * len(y)))); idx = order[:k]; pr = prob[idx].argmax(1)
        out[f"acc@{int(c * 100)}"] = float((pr == y[idx]).mean())
        out[f"balacc@{int(c * 100)}"] = float(balanced_accuracy_score(y[idx], pr))
    return out

def by_source(y, prob, sources):
    rows = {}
    for s in sorted(set(sources)):
        m = np.asarray(sources) == s
        if m.sum() < 20: continue
        pr = prob[m].argmax(1)
        rows[s] = {"n": int(m.sum()), "balanced_accuracy": balanced_accuracy_score(y[m], pr),
                   "macro_f1": f1_score(y[m], pr, average="macro", labels=LABELS, zero_division=0),
                   "macro_auroc": safe_auc(y[m], prob[m], "roc"), "accuracy": float((pr == y[m]).mean())}
    return rows

def mean_std(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if not len(v): return "n/a"
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.4f} (n=1)"

# ---- C4 shift-aware reliability: label-shift (class-prior) adaptation on an unlabelled target site.
#      EM of Saerens et al.: re-estimates the target class prior from the model's own calibrated posteriors,
#      then re-weights the posteriors. Uses NO target labels (labels are only used afterwards for scoring).
def em_label_shift(prob, src_prior, iters=200, tol=1e-6):
    src = np.clip(src_prior, 1e-6, None); pt = src.copy()
    for _ in range(iters):
        q = prob * (pt / src); q = q / q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - pt).max() < tol:
            pt = new; break
        pt = new
    q = prob * (pt / src); q = q / q.sum(1, keepdims=True)
    return q, pt

def sitewise_label_shift(prob, sources, src_prior):
    """adapts each target site (hospital/source) separately, as a deployed model would"""
    out = np.zeros_like(prob); priors = {}
    for s in sorted(set(sources)):
        m = np.asarray(sources) == s
        out[m], priors[s] = em_label_shift(prob[m], src_prior, iters=EM_ITERS)
    return out, priors

# ---- paired significance tests (full model vs an ablation, same seed, same images)
def mcnemar_test(y, pa, pb):
    """exact-continuity McNemar on correct/incorrect decisions of two models"""
    from scipy.stats import chi2
    a, b = (pa.argmax(1) == y), (pb.argmax(1) == y)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    stat = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
    return {"only_full_correct": n01, "only_ablation_correct": n10, "p_mcnemar": float(chi2.sf(stat, 1))}

def paired_bootstrap_delta(y, pa, pb, groups, n_boot=N_BOOT, seed=SEED):
    """lesion-level paired bootstrap of the difference (full - ablation) in balanced accuracy, macro-F1, macro-AUROC"""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(np.asarray(groups)); members = [np.where(codes == g)[0] for g in range(len(uniq))]
    fa, fb = pa.argmax(1), pb.argmax(1); out = {"balanced_accuracy": [], "macro_f1": [], "macro_auroc": []}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]); yy = y[idx]
        out["balanced_accuracy"].append(balanced_accuracy_score(yy, fa[idx]) - balanced_accuracy_score(yy, fb[idx]))
        out["macro_f1"].append(f1_score(yy, fa[idx], average="macro", labels=LABELS, zero_division=0) - f1_score(yy, fb[idx], average="macro", labels=LABELS, zero_division=0))
        out["macro_auroc"].append(safe_auc(yy, pa[idx], "roc") - safe_auc(yy, pb[idx], "roc"))
    res = {}
    for k, v in out.items():
        v = np.asarray(v); v = v[np.isfinite(v)]
        res[f"delta_{k}"] = float(np.mean(v)); res[f"delta_{k}_ci"] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        res[f"p_{k}"] = float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
    return res
# ============================ 7. PLOTTING HELPERS ============================
NICE = [c.upper() for c in CLASSES]

def plot_curves(hist, tag):
    h = pd.DataFrame(hist)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(h.epoch, h.train_loss, label="train"); axes[0].plot(h.epoch, h.val_loss, label="validation")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    axes[1].plot(h.epoch, h.train_balacc, label="train bal. acc"); axes[1].plot(h.epoch, h.val_balacc, label="val bal. acc")
    axes[1].plot(h.epoch, h.val_macro_f1, label="val macro-F1", ls="--")
    if "val_score" in h: axes[1].plot(h.epoch, h.val_score, label="val selection score", lw=2)
    best = h.loc[(h.val_score if "val_score" in h else h.val_balacc).idxmax()]
    axes[1].axvline(best.epoch, color="gray", ls=":", label=f"best epoch {int(best.epoch)}")
    axes[1].set_title("Balanced accuracy / macro-F1 / selection score"); axes[1].set_xlabel("epoch"); axes[1].legend()
    axes[2].plot(h.epoch, h.lr, color="k"); axes[2].set_title("Learning rate (first group)"); axes[2].set_xlabel("epoch")
    plt.suptitle(tag); plt.tight_layout()
    savefig(f"{tag}_training_curves")

def plot_confusion(y, prob, tag, split_name):
    cm = confusion_matrix(y, prob.argmax(1), labels=LABELS)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=NICE, yticklabels=NICE, ax=axes[0], cbar=False)
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", xticklabels=NICE, yticklabels=NICE, ax=axes[1], vmin=0, vmax=1)
    for ax, t in zip(axes, ["Counts", "Row-normalised (recall)"]):
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(t)
    plt.suptitle(f"{tag} - {split_name}"); plt.tight_layout()
    savefig(f"{tag}_confusion_{split_name}")

def plot_roc_pr(y, prob, tag, split_name):
    yb = label_binarize(y, classes=LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for k, c in enumerate(CLASSES):
        if 0 < yb[:, k].sum() < len(y):
            f, t, _ = roc_curve(yb[:, k], prob[:, k])
            axes[0].plot(f, t, color=CLASS_COLORS[c], label=f"{c.upper()} (AUC {auc(f, t):.3f})")
            pr, rc, _ = precision_recall_curve(yb[:, k], prob[:, k])
            axes[1].plot(rc, pr, color=CLASS_COLORS[c], label=f"{c.upper()} (AP {average_precision_score(yb[:, k], prob[:, k]):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_title(f"ROC (macro AUC {safe_auc(y, prob, 'roc'):.3f})"); axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[1].set_title(f"Precision-recall (macro AP {safe_auc(y, prob, 'pr'):.3f})"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    for ax in axes: ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
    plt.suptitle(f"{tag} - {split_name}"); plt.tight_layout()
    savefig(f"{tag}_roc_pr_{split_name}")

def plot_reliability(y, prob_raw, prob_cal, tag, split_name, n_bins=ECE_BINS):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for prob, lab in [(prob_raw, "before scaling"), (prob_cal, "after temperature scaling")]:
        conf = prob.max(1); acc = (prob.argmax(1) == y).astype(float)
        edges = np.linspace(0, 1, n_bins + 1); xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 5: xs.append(conf[m].mean()); ys.append(acc[m].mean())
        ax.plot(xs, ys, "o-", label=f"{lab} (ECE {ece_score(prob, y):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability - {tag} - {split_name}"); ax.legend()
    savefig(f"{tag}_reliability_{split_name}")

def plot_perclass_f1(tables, tag):
    df = pd.DataFrame({k: v["f1"] for k, v in tables.items()})
    ax = df.plot(kind="bar", figsize=(9, 4), width=0.8)
    ax.set_ylim(0, 1); ax.set_ylabel("F1"); ax.set_xlabel(""); ax.set_title(f"Per-class F1 - {tag}")
    plt.xticks(rotation=0)
    savefig(f"{tag}_perclass_f1")

def plot_risk_coverage(curves, tag):
    """curves: {label: (y, prob)}"""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for lab, (y, prob) in curves.items():
        cov, risk, aurc = risk_coverage(y, prob)
        ax.plot(cov, risk, label=f"{lab} (AURC {aurc:.3f})")
    ax.set_xlabel("Coverage (share of cases the model decides)"); ax.set_ylabel("Risk (error rate)")
    ax.set_title(f"Selective prediction - {tag}"); ax.legend(); ax.set_xlim(0, 1)
    savefig(f"{tag}_risk_coverage")
# ============================ 8. PYTORCH, DATASETS (image + clinical metadata), AUGMENTATION ============================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.transforms import v2 as T
import timm

torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPU = torch.cuda.device_count()
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| timm", timm.__version__)
print("device:", DEVICE, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(N_GPU)])
if DEVICE.type != "cuda":
    print("WARNING: no GPU - turn on GPU T4 x2 in the notebook settings.")

def set_seed(s):
    global CUR_SEED
    CUR_SEED = s
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
geom_train = T.Compose([T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), antialias=True),
                        T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(45)])
color_mild = T.ColorJitter(0.1, 0.1, 0.1, 0.02)
eval_tf = T.Compose([T.Resize(EVAL_RESIZE, antialias=True), T.CenterCrop(IMG_SIZE)])
erase = T.RandomErasing(p=0.25, scale=(0.02, 0.1), value=0)
CPATH_COL = "cpath"          # switched to "cpath_nofov" only for the no-FOV-crop ablation

def norm(x_uint8):
    return (x_uint8.float() / 255.0 - MEAN) / STD

def drop_meta(m):
    """metadata augmentation: each property missing with p=META_DROP_PROP (age, sex, site groups)"""
    m = m.copy()
    if random.random() < META_DROP_PROP: m[0] = 0.0; m[1] = 1.0
    if random.random() < META_DROP_PROP: m[2:4] = 0.0
    if random.random() < META_DROP_PROP: m[4:] = 0.0
    return m

class SkinDataset(Dataset):
    def __init__(self, df, train=False):
        self.paths = df[CPATH_COL].tolist(); self.y = df["label"].astype(int).tolist(); self.train = train
        self.meta = np.stack([(EXT_META if e else HAM_META)[i] for e, i in zip(df["is_ext"], df["meta_idx"])]).astype(np.float32)
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        m = self.meta[i]
        if not self.train:
            return norm(eval_tf(x)), torch.from_numpy(m), self.y[i], i
        return erase(norm(color_mild(geom_train(x)))), torch.from_numpy(drop_meta(m)), self.y[i], i

def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)

def make_loader(df, train=False, batch_size=BATCH_SIZE):
    g = torch.Generator(); g.manual_seed(CUR_SEED)
    return DataLoader(SkinDataset(df, train), batch_size=batch_size if train else batch_size * 2,
                      shuffle=train, drop_last=train, num_workers=NUM_WORKERS, pin_memory=True,
                      persistent_workers=False, worker_init_fn=seed_worker, generator=g)

def rebuild_eval_loaders():
    global val_loader, test_loader, ext_loader
    val_loader, test_loader, ext_loader = make_loader(val_df), make_loader(test_df), make_loader(ext)

def use_fov_cache(fov):
    """switches every split between the FOV-cropped cache and the plain cache (ablation only)"""
    global CPATH_COL, train_df, val_df, test_df
    if not fov and not all("cpath_nofov" in d.columns for d in (train_df, val_df, test_df, ext)):
        build_cache(CACHE_DIR_NOFOV, "cpath_nofov", fov=False)
        m = dict(zip(ham["image_id"], ham["cpath_nofov"]))
        for d in (train_df, val_df, test_df):
            d["cpath_nofov"] = d["image_id"].map(m)
    CPATH_COL = "cpath" if fov else "cpath_nofov"
    rebuild_eval_loaders()

rebuild_eval_loaders()
class_counts = np.bincount(train_df["label"], minlength=NUM_CLASSES)
LOG_PRIOR_NP = np.log(class_counts / class_counts.sum())
LOG_PRIOR = torch.tensor(LOG_PRIOR_NP, dtype=torch.float32).to(DEVICE)
print("train class counts:", dict(zip(CLASSES, class_counts.tolist())))

def unnormalize(x):
    return (x.cpu() * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
# ============================ 10. TRAINING ENGINE (EMA, loss, bad-run guard, evaluation) ============================
def unwrap(m):
    return m.module if isinstance(m, nn.DataParallel) else m

class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(unwrap(model)).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0
    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = unwrap(model).state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])

def la_ce(logits, y, tau):
    return F.cross_entropy(logits.float() + tau * LOG_PRIOR, y, label_smoothing=LABEL_SMOOTHING)

def sym_kl(a, b):
    pa, pb = F.log_softmax(a.float(), 1), F.log_softmax(b.float(), 1)
    return 0.5 * (F.kl_div(pa, pb, log_target=True, reduction="batchmean") + F.kl_div(pb, pa, log_target=True, reduction="batchmean"))

@torch.no_grad()
def predict(model, loader):
    model.eval(); L, Fe, Y = [], [], []
    for x, mt, y, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP and DEVICE.type == "cuda"):
            lo, fe = model(x.to(DEVICE, non_blocking=True), mt.to(DEVICE, non_blocking=True))
        L.append(lo.float().cpu()); Fe.append(fe.float().cpu()); Y.append(y)
    return torch.cat(L).numpy(), torch.cat(Fe).numpy(), torch.cat(Y).numpy()

@torch.no_grad()
def predict_tta(model, loader):
    """test-time augmentation: mean logits over identity, h-flip, v-flip, h+v flip (only used for final evaluation)"""
    if not TTA:
        return predict(model, loader)
    model.eval(); L, Fe, Y = [], [], []
    for x, mt, y, _ in loader:
        x = x.to(DEVICE, non_blocking=True); mt = mt.to(DEVICE, non_blocking=True); acc, f0 = 0, None
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP and DEVICE.type == "cuda"):
            for k, xv in enumerate([x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)]):
                lo, fe = model(xv, mt); acc = acc + lo.float()
                if k == 0: f0 = fe
        L.append((acc / 4).cpu()); Fe.append(f0.float().cpu()); Y.append(y)
    return torch.cat(L).numpy(), torch.cat(Fe).numpy(), torch.cat(Y).numpy()

class BadRunGuard:
    def __init__(self, cfg):
        self.cfg = cfg; self.best = -1.0; self.best_ep = 0
        self.prev_vloss = None; self.vloss_up = 0; self.collapse = 0
    def check(self, ep, tr_loss, tr_bal, va_loss, va_bal, recalls, share):
        c = self.cfg
        if not (np.isfinite(tr_loss) and np.isfinite(va_loss)):
            return ("loss became NaN/inf",
                    "lower the learning rates 2-5x (LR_NEW / LR_CNN or the baseline LR) or set GRAD_CLIP=0.5; check that images load")
        if va_bal > self.best + c["plateau_delta"]:
            self.best, self.best_ep = va_bal, ep
        if ep == c["check_epoch"] and self.best < c["min_balacc_at_check"]:
            return (f"warm-up check failed: best val balanced accuracy {self.best:.3f} < {c['min_balacc_at_check']} at epoch {ep}",
                    "learning too slowly: check labels/paths, raise the head LR, or reduce augmentation strength")
        if ep - self.best_ep >= c["plateau_epochs"] and self.best < c["target_balacc"]:
            return (f"plateau: no gain for {ep - self.best_ep} epochs while best val balanced accuracy {self.best:.3f} < {c['target_balacc']}",
                    "model stuck at a low level: try higher LR, longer warm-up, or a different loss setting")
        self.vloss_up = self.vloss_up + 1 if (self.prev_vloss is not None and va_loss > self.prev_vloss) else 0
        self.prev_vloss = va_loss
        if tr_bal - va_bal > c["overfit_gap"] and self.vloss_up >= c["overfit_epochs"]:
            return (f"overfitting: train-val balanced accuracy gap {tr_bal - va_bal:.3f} and val loss rising {self.vloss_up} epochs",
                    "increase regularisation (DROPOUT, WEIGHT_DECAY, augmentation) or freeze more backbone layers")
        bad = ep > c["check_epoch"] and ((np.asarray(recalls) == 0).sum() >= 2 or max(share) > c["collapse_max_share"])
        self.collapse = self.collapse + 1 if bad else 0
        if self.collapse >= c["collapse_epochs"]:
            return (f"class collapse: {int((np.asarray(recalls) == 0).sum())} classes with zero recall / max prediction share {max(share):.2f}",
                    "imbalance handling failed: raise LA_TAU, lower LR, or check the label mapping")
        return None

def run_training(tag, model, param_groups, use_fasm=False, tau=LA_TAU, cons_lambda=0.0, stop_on_bad=True):
    ckpt_last, ckpt_best = f"{CKPT_DIR}/{tag}_last.pt", f"{CKPT_DIR}/{tag}_best.pt"
    model = model.to(DEVICE)
    ema = EMA(model, EMA_DECAY); ema.m.to(DEVICE)
    net = nn.DataParallel(model) if (USE_DATAPARALLEL and N_GPU > 1) else model
    opt = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    train_loader = make_loader(train_df, train=True)
    steps, warm = len(train_loader) * SCHED_EPOCHS, len(train_loader) * WARMUP_EPOCHS
    def lr_factor(s):
        if s < warm:
            return 0.01 + 0.99 * s / warm
        if s >= steps:
            return 0.01
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP and DEVICE.type == "cuda")
    guard = BadRunGuard(GUARD)
    start, hist, best, best_ep, t_train = 1, [], -1.0, 0, 0.0
    if RESUME and os.path.exists(ckpt_last):
        ck = torch.load(ckpt_last, map_location=DEVICE, weights_only=False)
        unwrap(net).load_state_dict(ck["model"]); ema.m.load_state_dict(ck["ema"]); ema.n = ck["ema_n"]
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        hist, best, best_ep, t_train = ck["hist"], ck["best"], ck["best_ep"], ck["t_train"]
        guard.__dict__.update(ck["guard"]); start = ck["epoch"] + 1
        print(f"[{tag}] resumed from epoch {ck['epoch']} (best val score {best:.4f} at epoch {best_ep})")
    if N_GPU: torch.cuda.reset_peak_memory_stats()
    stop_reason = None
    print(f"[{tag}] training: {len(train_df)} images, {len(train_loader)} steps/epoch, FASM={use_fasm}, tau={tau}, consistency={cons_lambda}, seed={CUR_SEED}")
    print(f"{'ep':>3} {'tr_loss':>8} {'va_loss':>8} {'tr_bal':>7} {'va_bal':>7} {'va_F1':>7} {'score':>7} {'beta':>5} {'best':>7} {'lr':>9} {'s/ep':>6} {'ETA':>7}")
    for ep in range(start, EPOCHS + 1):
        t0 = time.time(); net.train(); tot, n, P, Yt = 0.0, 0, [], []
        lam = cons_lambda * min(1.0, max(0.0, (ep - CONS_START + 1) / CONS_RAMP)) if use_fasm else 0.0
        for x, mt, y, _ in train_loader:
            x, mt, y = x.to(DEVICE, non_blocking=True), mt.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            mix = random.random() < MIX_PROB
            if mix:   # Mixup (images and metadata)
                mlam = float(np.random.beta(MIX_ALPHA, MIX_ALPHA)); perm = torch.randperm(x.shape[0], device=DEVICE)
                x = mlam * x + (1 - mlam) * x[perm]; mt = mlam * mt + (1 - mlam) * mt[perm]; y2 = y[perm]
            def cls_loss(lg):
                return mlam * la_ce(lg, y, tau) + (1 - mlam) * la_ce(lg, y2, tau) if mix else la_ce(lg, y, tau)
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP and DEVICE.type == "cuda"):
                if use_fasm and random.random() < FASM_PROB:
                    B = x.shape[0]
                    lo, _ = net(torch.cat([x, fasm(x)]), torch.cat([mt, mt]))
                    l1, l2 = lo[:B], lo[B:]
                    loss = 0.5 * (cls_loss(l1) + cls_loss(l2)) + (lam * sym_kl(l1, l2) if lam > 0 else 0.0)
                else:
                    l1, _ = net(x, mt)
                    loss = cls_loss(l1)
            if not torch.isfinite(loss):
                tot, n = float("nan"), 1
                break
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unwrap(net).parameters(), GRAD_CLIP)
            scaler.step(opt); scaler.update(); sched.step(); ema.update(net)
            tot += loss.item() * len(y); n += len(y)
            P.append(l1.argmax(1).detach().cpu()); Yt.append(y.cpu())
        tr_loss = tot / max(n, 1)
        tr_bal = balanced_accuracy_score(torch.cat(Yt).numpy(), torch.cat(P).numpy()) if P else 0.0
        vl, _, vy = predict(ema.m, val_loader)
        va_loss = float(F.cross_entropy(torch.from_numpy(vl), torch.from_numpy(vy)).item())
        beta, va_score, va_bal, va_f1 = select_beta(vl, vy)
        vp = adjust_logits(vl, beta).argmax(1)
        recalls = recall_score(vy, vp, labels=LABELS, average=None, zero_division=0)
        share = np.bincount(vp, minlength=NUM_CLASSES) / len(vp)
        if va_score > best + 1e-4:
            best, best_ep = va_score, ep
            torch.save({"model": ema.m.state_dict(), "epoch": ep, "val_score": va_score, "beta": beta}, ckpt_best)
        dt = time.time() - t0; t_train += dt
        hist.append(dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss, train_balacc=tr_bal, val_balacc=va_bal,
                         val_macro_f1=va_f1, val_score=va_score, beta=beta, lr=opt.param_groups[0]["lr"], cons_lambda=lam, sec=dt))
        eta = dt * (EPOCHS - ep)
        print(f"{ep:>3} {tr_loss:>8.4f} {va_loss:>8.4f} {tr_bal:>7.4f} {va_bal:>7.4f} {va_f1:>7.4f} {va_score:>7.4f} {beta:>5.1f} {best:>7.4f} "
              f"{opt.param_groups[0]['lr']:>9.2e} {dt:>6.0f} {eta / 60:>6.0f}m")
        reason = guard.check(ep, tr_loss, tr_bal, va_loss, va_bal, recalls, share)
        torch.save({"model": unwrap(net).state_dict(), "ema": ema.m.state_dict(), "ema_n": ema.n, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "hist": hist, "best": best,
                    "best_ep": best_ep, "t_train": t_train, "guard": guard.__dict__, "epoch": ep}, ckpt_last)
        if reason:
            stop_reason = {"epoch": ep, "reason": reason[0], "suggestion": reason[1]}
            msg = (f"\n{'!' * 80}\n[{tag}] BAD RUN STOPPED at epoch {ep}\nWHY : {reason[0]}\nFIX : {reason[1]}\n"
                   f"Share this message + the epoch table above with Claude for corrected code.\n{'!' * 80}")
            print(msg)
            with open(f"{OUT}/STOP_REASON_{tag}.txt", "w") as f:
                f.write(msg)
            pd.DataFrame(hist).to_csv(f"{OUT}/tables/{tag}_training_history.csv", index=False)
            if stop_on_bad:
                raise RuntimeError(f"[{tag}] stopped by the bad-run guard: {reason[0]}")
            break
        if ep - best_ep >= PATIENCE:
            print(f"[{tag}] early stopping: no validation improvement for {PATIENCE} epochs (best epoch {best_ep})")
            break
    pd.DataFrame(hist).to_csv(f"{OUT}/tables/{tag}_training_history.csv", index=False)
    peak = torch.cuda.max_memory_allocated() / 1e9 if N_GPU else float("nan")
    return dict(tag=tag, hist=hist, best_path=ckpt_best, best_epoch=best_ep, best_val_score=best,
                epochs_run=len(hist), train_hours=t_train / 3600, sec_per_epoch=float(np.mean([h["sec"] for h in hist])),
                peak_gpu_gb=peak, stop_reason=stop_reason)

def fit_temperature(logits, y):
    lt = torch.zeros(1, requires_grad=True)
    L, Y = torch.from_numpy(logits).float(), torch.from_numpy(y).long()
    opt = torch.optim.LBFGS([lt], lr=0.05, max_iter=200)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(L / lt.exp(), Y); loss.backward(); return loss
    opt.step(closure)
    return float(lt.exp().item())

def evaluate_run(tag, model, best_path, plots=True):
    """loads the best (EMA) weights, calibrates on validation, evaluates test + external with lesion-level bootstrap CIs"""
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=False)["model"])
    model.to(DEVICE).eval()
    res = {}
    vl, _, vy = predict_tta(model, val_loader)
    beta = select_beta(vl, vy)[0]                       # chosen on validation only
    Tm = fit_temperature(adjust_logits(vl, beta), vy)    # temperature on the corrected validation logits
    res["prior_beta"], res["temperature"] = beta, Tm
    print(f"[{tag}] post-hoc prior correction beta={beta:.1f} | temperature={Tm:.3f} (both fitted on validation)")
    out_sets = {}
    for split_name, df, loader in [("test", test_df, test_loader), ("external", ext, ext_loader)]:
        lo, fe, y = predict_tta(model, loader)
        la = adjust_logits(lo, beta)
        p_raw, p_cal = softmax_np(la), softmax_np(la / Tm)
        m, ci = metrics_with_ci(y, p_cal, df["group"].values)
        m["ece_before_scaling"] = ece_score(p_raw, y)
        p0 = softmax_np(lo).argmax(1)                    # balanced rule (beta = 0) kept for reference
        m["balanced_accuracy_beta0"] = balanced_accuracy_score(y, p0)
        m["macro_f1_beta0"] = f1_score(y, p0, average="macro", labels=LABELS, zero_division=0)
        m.update(selective_metrics(y, p_cal))
        res[split_name] = {"metrics": m, "ci95": ci, "per_class": per_class_table(y, p_cal).round(4).to_dict()}
        if split_name == "external":
            res["external_by_source"] = by_source(y, p_cal, df["source"].values)
        save_predictions(tag, split_name, df, lo, p_cal)
        out_sets[split_name] = dict(y=y, p_raw=p_raw, p_cal=p_cal, feats=fe, logits=lo)
        if plots:
            plot_confusion(y, p_cal, tag, split_name)
            plot_roc_pr(y, p_cal, tag, split_name)
            plot_reliability(y, p_raw, p_cal, tag, split_name)
    if plots:
        plot_risk_coverage({"HAM10000 test": (out_sets["test"]["y"], out_sets["test"]["p_cal"]),
                            "External": (out_sets["external"]["y"], out_sets["external"]["p_cal"])}, tag)
    p_val = softmax_np(adjust_logits(vl, beta) / Tm)
    save_predictions(tag, "val", val_df, vl, p_val)
    out_sets["val"] = dict(y=vy, p_cal=p_val)
    # C4: site-wise label-shift adaptation on the external sites (no external labels used)
    src_prior = p_val.mean(0)
    ye, pe = out_sets["external"]["y"], out_sets["external"]["p_cal"]
    q, priors = sitewise_label_shift(pe, ext["source"].values, src_prior)
    m, ci = metrics_with_ci(ye, q, ext["group"].values); m.update(selective_metrics(ye, q))
    true_prior = {s: np.bincount(ye[ext["source"].values == s], minlength=NUM_CLASSES) / max((ext["source"].values == s).sum(), 1) for s in priors}
    res["external_labelshift"] = {"metrics": m, "ci95": ci, "per_class": per_class_table(ye, q).round(4).to_dict(),
                                  "estimated_prior": {s: dict(zip(CLASSES, np.round(v, 4))) for s, v in priors.items()},
                                  "true_prior": {s: dict(zip(CLASSES, np.round(v, 4))) for s, v in true_prior.items()}}
    res["external_labelshift_by_source"] = by_source(ye, q, ext["source"].values)
    save_predictions(tag, "external_labelshift", ext, out_sets["external"]["logits"], q)
    out_sets["external_labelshift"] = dict(y=ye, p_cal=q)
    print(f"[{tag}] site-wise label-shift adaptation: external bal-acc {res['external']['metrics']['balanced_accuracy']:.4f} -> {m['balanced_accuracy']:.4f}, "
          f"macro-F1 {res['external']['metrics']['macro_f1']:.4f} -> {m['macro_f1']:.4f}, accuracy {res['external']['metrics']['accuracy']:.4f} -> {m['accuracy']:.4f}")
    return res, out_sets

def efficiency(model, tag):
    model = model.to(DEVICE).eval()
    total = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    gflops = float("nan")
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE), torch.zeros(1, META_DIM, device=DEVICE))
        gflops = fc.get_total_flops() / 1e9
    except Exception as e:
        print("FLOP count failed:", e)
    timings = {}
    if DEVICE.type == "cuda":
        for bs in [1, 64]:
            x = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device=DEVICE); mz = torch.zeros(bs, META_DIM, device=DEVICE)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                for _ in range(10): model(x, mz)
                torch.cuda.synchronize(); t0 = time.time(); reps = 50 if bs == 1 else 10
                for _ in range(reps): model(x, mz)
                torch.cuda.synchronize()
            timings[bs] = (time.time() - t0) / reps / bs * 1000
    return {"model": tag, "params_M": round(total, 2), "trainable_params_M": round(trainable, 2),
            "GFLOPs_per_image": round(gflops, 2), "latency_ms_batch1": round(timings.get(1, float("nan")), 2),
            "ms_per_image_batch64": round(timings.get(64, float("nan")), 3)}

def summary_row(tag, res, split_name):
    m, ci = res[split_name]["metrics"], res[split_name]["ci95"]
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "macro_auprc", "mcc", "cohen_kappa",
            "melanoma_sensitivity", "melanoma_specificity", "ece", "ece_before_scaling",
            "balanced_accuracy_beta0", "macro_f1_beta0", "aurc", "acc@80", "balacc@80"]
    return {"model": tag, "set": split_name, **fmt_ci(m, ci, keys)}

def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
# ============================ 9. RoFD MODEL + C1 FASM + C2 TSM + C3 LP-FT ============================
TSM_STATE = {"on": False}   # switched per variant; only active in training mode

def make_tsm_hook(n_prefix):
    """C2: Token-Statistics Mixing. Mixes per-image channel mean/std of patch tokens across the batch."""
    def hook(module, inputs, output):
        if not (module.training and TSM_STATE["on"]) or torch.rand(1).item() > TSM_PROB:
            return output
        x = output
        pre, tok = x[:, :n_prefix], x[:, n_prefix:]
        B = tok.shape[0]
        if B < 2:
            return output
        mu = tok.mean(1, keepdim=True); sig = (tok.var(1, keepdim=True) + 1e-6).sqrt()
        tn = (tok - mu) / sig
        lam = torch.distributions.Beta(TSM_ALPHA, TSM_ALPHA).sample((B, 1, 1)).to(tok.device, tok.dtype)
        perm = torch.randperm(B, device=tok.device)
        mu2 = lam * mu + (1 - lam) * mu[perm]; sig2 = lam * sig + (1 - lam) * sig[perm]
        return torch.cat([pre, tn * sig2 + mu2], 1)
    return hook

def fasm(x, ratio=FASM_RATIO):
    """C1: Fourier Amplitude Style Mixing. Swaps/mixes the low-frequency amplitude (colour, illumination,
    device 'style') between images and keeps the phase (lesion structure)."""
    xf = x.float()
    f = torch.fft.fft2(xf, dim=(-2, -1))
    amp, pha = f.abs(), f.angle()
    amp = torch.fft.fftshift(amp, dim=(-2, -1))
    B, C, H, W = amp.shape
    b = max(1, int(min(H, W) * ratio)); ch, cw = H // 2, W // 2
    perm = torch.randperm(B, device=x.device)
    lam = torch.rand(B, 1, 1, 1, device=x.device)
    reg = amp[:, :, ch - b:ch + b, cw - b:cw + b]
    amp = amp.clone()
    amp[:, :, ch - b:ch + b, cw - b:cw + b] = lam * reg + (1 - lam) * reg[perm]
    amp = torch.fft.ifftshift(amp, dim=(-2, -1))
    out = torch.fft.ifft2(torch.polar(amp, pha), dim=(-2, -1)).real
    return out.to(x.dtype)

class RoFD(nn.Module):
    def __init__(self, num_classes, pretrained=True, use_meta=True):
        super().__init__()
        self.backbone = timm.create_model(VIT_NAME, pretrained=pretrained, img_size=IMG_SIZE, num_classes=0,
                                          drop_path_rate=DROP_PATH)
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        d = self.backbone.num_features
        self.use_meta = use_meta
        hm = META_DIM_HIDDEN if use_meta else 0
        if use_meta:   # clinical metadata branch (two dense layers, as in the ISIC 2019 winning design)
            self.meta_net = nn.Sequential(nn.Linear(META_DIM, hm), nn.BatchNorm1d(hm), nn.ReLU(), nn.Dropout(0.4),
                                          nn.Linear(hm, hm), nn.BatchNorm1d(hm), nn.ReLU(), nn.Dropout(0.4))
        self.head = nn.Sequential(nn.LayerNorm(d + hm), nn.Dropout(DROPOUT), nn.Linear(d + hm, num_classes))
        for i in TSM_BLOCKS:
            self.backbone.blocks[i].register_forward_hook(make_tsm_hook(self.n_prefix))
        self.cam_mode, self.cam_feat = False, None
        self.backbone.blocks[-1].register_forward_hook(self._cam_hook)
    def _cam_hook(self, module, inputs, output):
        if self.cam_mode:
            output.retain_grad(); self.cam_feat = output
    def forward(self, x, meta=None):
        f = self.backbone(x)
        if self.use_meta:
            if meta is None:
                meta = torch.zeros(x.shape[0], META_DIM, device=x.device)
            meta = meta.to(f.dtype)
            if self.training and META_DROP_ALL > 0:    # whole-vector dropout: the model must also work without metadata
                keep = (torch.rand(meta.shape[0], 1, device=meta.device) > META_DROP_ALL).to(meta.dtype)
                miss = torch.zeros_like(meta); miss[:, 1] = 1.0
                meta = meta * keep + miss * (1 - keep)
            f = torch.cat([f, self.meta_net(meta.float()).to(f.dtype)], 1)
        return self.head(f), f

def llrd_groups(model, base_lr, decay, head_lr):
    """layer-wise LR decay: top block gets base_lr, each block below gets x decay; embeddings get the lowest."""
    bb = model.backbone; n = len(bb.blocks); groups = []
    for i, blk in enumerate(bb.blocks):
        groups.append({"params": list(blk.parameters()), "lr": base_lr * decay ** (n - 1 - i)})
    emb = [p for nme, p in bb.named_parameters() if not nme.startswith("blocks.") and not nme.startswith("norm")]
    groups.append({"params": emb, "lr": base_lr * decay ** n})
    groups.append({"params": list(bb.norm.parameters()), "lr": base_lr})
    head_p = list(model.head.parameters()) + (list(model.meta_net.parameters()) if model.use_meta else [])
    groups.append({"params": head_p, "lr": head_lr})
    return groups

def linear_probe(model, epochs=LP_EPOCHS):
    """C3 stage 1: train only the head on frozen foundation features (no TSM/FASM)."""
    model = model.to(DEVICE)
    for p in model.backbone.parameters(): p.requires_grad = False
    opt = torch.optim.AdamW([p for n_, p in model.named_parameters() if not n_.startswith("backbone.")], lr=LR_LP, weight_decay=WEIGHT_DECAY)
    loader = make_loader(train_df, train=True)
    net = nn.DataParallel(model) if (USE_DATAPARALLEL and N_GPU > 1) else model
    TSM_STATE["on"] = False
    scaler = torch.amp.GradScaler("cuda", enabled=AMP and DEVICE.type == "cuda")
    for ep in range(1, epochs + 1):
        net.train(); model.backbone.eval(); t0 = time.time(); tot, n = 0.0, 0
        for x, mt, y, _ in loader:
            x, mt, y = x.to(DEVICE, non_blocking=True), mt.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP and DEVICE.type == "cuda"):
                lo, _ = net(x, mt); loss = la_ce(lo, y, LA_TAU)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        vl, _, vy = predict(model, val_loader)
        b, s, ba, f1 = select_beta(vl, vy)
        print(f"  [LP {ep}/{epochs}] loss {tot / n:.4f} | val bal-acc {ba:.4f} | val macro-F1 {f1:.4f} | {time.time() - t0:.0f}s")
    for p in model.backbone.parameters(): p.requires_grad = True
    return model

def build_rofd(cfg, pretrained=True):
    return RoFD(NUM_CLASSES, pretrained=pretrained, use_meta=cfg["meta"])
# ============================ 10b. MULTI-SEED BOOKKEEPING (shared) ============================
AGG_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "mcc", "melanoma_sensitivity", "ece", "aurc", "acc@80"]

def seed_table(runs, name_key):
    """mean ± std over seeds for every model/variant in runs (dict tag -> record)"""
    names = list(dict.fromkeys(r[name_key] for r in runs.values() if "results" in r))
    rows = []
    for nm in names:
        rs = [r for r in runs.values() if r.get(name_key) == nm and "results" in r]
        row = {name_key: nm, "seeds": ",".join(str(r["seed"]) for r in rs)}
        for s in ["test", "external", "external_labelshift"]:
            if not all(s in r["results"] for r in rs): continue
            for k in AGG_KEYS:
                row[f"{s}_{k}"] = mean_std([r["results"][s]["metrics"].get(k, np.nan) for r in rs])
        rows.append(row)
    return pd.DataFrame(rows).set_index(name_key) if rows else pd.DataFrame()

def source_table(runs, name_key):
    rows = []
    for nm in list(dict.fromkeys(r[name_key] for r in runs.values() if "results" in r)):
        rs = [r for r in runs.values() if r.get(name_key) == nm and "results" in r]
        srcs = sorted({s for r in rs for s in r["results"].get("external_by_source", {})})
        if not srcs: continue
        row = {name_key: nm}
        for src in srcs:
            vals = [r["results"].get("external_by_source", {}).get(src, {}) for r in rs]
            row[f"{src}_n"] = max([v.get("n", 0) for v in vals] or [0])
            row[f"{src}_balanced_accuracy"] = mean_std([v.get("balanced_accuracy", np.nan) for v in vals])
            row[f"{src}_macro_f1"] = mean_std([v.get("macro_f1", np.nan) for v in vals])
            row[f"{src}_macro_auroc"] = mean_std([v.get("macro_auroc", np.nan) for v in vals])
        rows.append(row)
    return pd.DataFrame(rows).set_index(name_key) if rows else pd.DataFrame()

PREV_DIR = None

def load_prev_probs(tag):
    """calibrated probabilities of a run finished in an attached previous output (for ensembles / paired tests)"""
    if not PREV_DIR: return None
    out = {}
    for k in ["val", "test", "external"]:
        p = f"{PREV_DIR}/predictions/{tag}_{k}.csv"
        if not os.path.exists(p): return None
        out[k] = pd.read_csv(p)[[f"prob_{c}" for c in CLASSES]].values
    return out

def load_previous_summary():
    """continues an earlier session: looks in /kaggle/working first, then in attached inputs (previous notebook output)"""
    cands = [f"{OUT}/results_summary.json"]
    for dp, dn, fn in os.walk(INPUT_ROOT):
        if "results_summary.json" in fn:
            cands.append(os.path.join(dp, "results_summary.json"))
    for p in cands:
        try:
            with open(p) as f:
                d = json.load(f)
            if d.get("run") == RUN_NAME and d.get("split_hash") == SPLIT_HASH:
                global PREV_DIR
                PREV_DIR = os.path.dirname(p)
                print("continuing from previous summary:", p, "| finished runs:", [t for t, r in d.get("runs", {}).items() if "results" in r])
                d.setdefault("skipped", []); d["skipped"] = []
                return d
        except Exception:
            pass
    return None
# ============================ 11. TRAIN + EVALUATE RoFD (variants x seeds) ============================
def vit_gradcam(model, x, m, cls_idx):
    model.cam_mode = True; model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        lo, _ = model(x, m); lo[0, cls_idx].backward()
    A = model.cam_feat[0, model.n_prefix:].detach().float(); G = model.cam_feat.grad[0, model.n_prefix:].detach().float()
    cam = F.relu((A * G.mean(0)).sum(1)); g = int(round(math.sqrt(cam.numel())))
    cam = cam.reshape(g, g); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    model.cam_mode = False
    return cam.cpu().numpy(), torch.softmax(lo.float(), 1)[0].detach().cpu().numpy()

def explain_and_profile(tag, model, sets):
    try:
        model.float().eval(); ds = SkinDataset(test_df)
        y_te, p_te = sets["test"]["y"], sets["test"]["p_cal"]; picks = []; r_ = np.random.default_rng(SEED)
        for k in LABELS:
            ok_i = np.where((y_te == k) & (p_te.argmax(1) == k))[0]; bad_i = np.where((y_te == k) & (p_te.argmax(1) != k))[0]
            if len(ok_i): picks.append((int(r_.choice(ok_i)), "correct"))
            if len(bad_i): picks.append((int(r_.choice(bad_i)), "wrong"))
        fig, axes = plt.subplots(len(picks), 2, figsize=(6.5, 3 * len(picks)))
        for r, (i, kind) in enumerate(picks):
            x, mt, y, _ = ds[i]; pk = int(p_te[i].argmax())
            cam, _ = vit_gradcam(model, x.unsqueeze(0).to(DEVICE), mt.unsqueeze(0).to(DEVICE), pk); img = unnormalize(x)
            axes[r, 0].imshow(img); axes[r, 0].set_title(f"true {CLASSES[y].upper()} | pred {CLASSES[pk].upper()} ({p_te[i].max():.2f}) [{kind}]", fontsize=8)
            axes[r, 1].imshow(img); axes[r, 1].imshow(cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC), cmap="jet", alpha=0.45)
            axes[r, 1].set_title("Grad-CAM (last ViT block)", fontsize=8)
            for ax in axes[r]: ax.axis("off")
        plt.tight_layout(); savefig(f"F_{tag}_gradcam")
    except Exception as e:
        print("Grad-CAM figure failed (results not affected):", repr(e))
    try:
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA
        fe, yy = sets["test"]["feats"], sets["test"]["y"]
        emb = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca").fit_transform(PCA(50, random_state=SEED).fit_transform(fe))
        plt.figure(figsize=(7, 6))
        for k, c in enumerate(CLASSES):
            m = yy == k; plt.scatter(emb[m, 0], emb[m, 1], s=6, color=CLASS_COLORS[c], label=c.upper(), alpha=0.7)
        plt.legend(markerscale=3); plt.title(f"t-SNE of {tag} features (HAM10000 test)"); plt.xticks([]); plt.yticks([])
        savefig(f"F_{tag}_tsne_test")
    except Exception as e:
        print("t-SNE failed:", repr(e))
    return efficiency(model, tag)

prev = load_previous_summary()
SUMMARY = prev if (prev and prev.get("split_hash") == SPLIT_HASH and prev.get("run") == RUN_NAME) else \
    {"run": RUN_NAME, "split_hash": SPLIT_HASH, "split_seed": SEED, "seeds": SEEDS, "runs": {}, "skipped": [],
     "data": {"train": len(train_df), "val": len(val_df), "test": len(test_df), "external": len(ext)},
     "config": {k: globals()[k] for k in ["IMG_SIZE", "EPOCHS", "SCHED_EPOCHS", "PATIENCE", "BATCH_SIZE", "LA_TAU",
                "LABEL_SMOOTHING", "DROP_PATH", "MIX_PROB", "VIT_NAME", "LP_EPOCHS", "LR_BASE", "LLRD", "LR_HEAD",
                "FASM_RATIO", "FASM_PROB", "CONS_LAMBDA", "TSM_BLOCKS", "TSM_PROB", "TTA", "EM_ITERS",
                "META_DIM_HIDDEN", "META_DROP_PROP", "META_DROP_ALL", "ABL_SEEDS", "FULL_SEEDS_TO_RUN", "ABL_TO_RUN"]},
     "fov_crop_stats": FOV_STATS}
est_h = None
SEED_PROBS = {}
ENS = {}
def seed_ensemble(vname):
    """C4: deep ensemble of the 3 seeds (mean calibrated probabilities), then site-wise label-shift adaptation"""
    d = SEED_PROBS.get(vname, {})
    if len(d) < 2: return None
    pv = np.mean([v["val"] for v in d.values()], 0); pt = np.mean([v["test"] for v in d.values()], 0); pe = np.mean([v["external"] for v in d.values()], 0)
    yt, ye = test_df["label"].values, ext["label"].values
    out = {}
    for nm, y, p, g in [("test", yt, pt, test_df["group"].values), ("external", ye, pe, ext["group"].values)]:
        m, ci = metrics_with_ci(y, p, g); m.update(selective_metrics(y, p)); out[nm] = {"metrics": m, "ci95": ci}
    q, _ = sitewise_label_shift(pe, ext["source"].values, pv.mean(0))
    m, ci = metrics_with_ci(ye, q, ext["group"].values); m.update(selective_metrics(ye, q))
    out["external_labelshift"] = {"metrics": m, "ci95": ci}
    out["external_by_source"] = by_source(ye, pe, ext["source"].values)
    out["external_labelshift_by_source"] = by_source(ye, q, ext["source"].values)
    save_predictions(f"{vname}-ens{len(d)}", "test", test_df, np.log(pt + 1e-12), pt)
    save_predictions(f"{vname}-ens{len(d)}", "external_labelshift", ext, np.log(q + 1e-12), q)
    print(f"[{vname} ensemble of {len(d)} seeds] TEST bal-acc {out['test']['metrics']['balanced_accuracy']:.4f} macro-F1 {out['test']['metrics']['macro_f1']:.4f} | "
          f"EXTERNAL+LS bal-acc {m['balanced_accuracy']:.4f} macro-F1 {m['macro_f1']:.4f}")
    return out

for tag_, rec_ in PREV_LOGGED.items():
    if tag_ not in SUMMARY["runs"]:
        v_, s_ = tag_.rsplit("_s", 1)
        SUMMARY["runs"][tag_] = {"variant": v_, "seed": int(s_), "source": "previous session log (same code and split)",
                                 "results": {k: (m if k.endswith("by_source") else {"metrics": dict(m)}) for k, m in rec_.items()}}
PLAN = [("RoFD", FULL_SEEDS_TO_RUN)] + ([(v, ABL_SEEDS) for v in ABL_TO_RUN] if RUN_ABLATION else [])
print("Run plan (priority order):", [(v, s) for v, s in PLAN])
for vname, seeds_v in PLAN:
    cfg = VARIANTS[vname]
    for seed in seeds_v:
        tag = f"{vname}_s{seed}"
        if tag in SUMMARY["runs"] and "results" in SUMMARY["runs"][tag] and "source" not in SUMMARY["runs"][tag]:
            pp = load_prev_probs(tag)
            if pp: SEED_PROBS.setdefault(vname, {})[seed] = pp
            print(f"[{tag}] already done in a previous session - skipped"); continue
        if est_h is not None and hours_used() + est_h > SESSION_BUDGET_HOURS:
            print(f"[{tag}] SKIPPED: not enough session time left ({hours_used():.1f} h used, ~{est_h:.1f} h needed). Re-run this script with the outputs attached to continue.")
            SUMMARY["skipped"].append(tag); continue
        print(f"\n{'=' * 100}\n{tag}: FASM={cfg['fasm']} TSM={cfg['tsm']} LP-FT={cfg['lpft']} META={cfg['meta']} FOV-crop={cfg['fov']}\n{'=' * 100}")
        first = (vname == "RoFD" and seed == FULL_SEEDS_TO_RUN[0])   # all figures/tables + guard halts on a bad run
        t_run = time.time()
        try:
            torch.cuda.empty_cache(); set_seed(seed); use_fov_cache(cfg["fov"])
            model = build_rofd(cfg)
            if cfg["lpft"]:
                model = linear_probe(model)
            groups = llrd_groups(model, LR_BASE, LLRD, LR_HEAD if cfg["lpft"] else 1e-3)
            TSM_STATE["on"] = cfg["tsm"]
            run = run_training(tag, model, groups, use_fasm=cfg["fasm"], tau=LA_TAU,
                               cons_lambda=CONS_LAMBDA if cfg["fasm"] else 0.0, stop_on_bad=first)
            TSM_STATE["on"] = False
            if first: plot_curves(run["hist"], tag)
            eval_model = build_rofd(cfg, pretrained=False)
            res, sets = evaluate_run(tag, eval_model, run["best_path"], plots=first)
            SEED_PROBS.setdefault(vname, {})[seed] = {k: sets[k]["p_cal"] for k in ["val", "test", "external"]}
            rec = {"variant": vname, "seed": seed, "config": cfg, "results": res,
                   "training": {k: v for k, v in run.items() if k != "hist"}}
            if first:
                savetable(pd.DataFrame([summary_row(tag, res, s) for s in ["test", "external"]]).set_index(["model", "set"]),
                          f"T2_{tag}_overall_metrics_95CI")
                for s in ["test", "external"]:
                    savetable(pd.DataFrame(res[s]["per_class"]).round(4), f"T3_{tag}_per_class_{s}")
                savetable(pd.DataFrame(res["external_by_source"]).T.round(4), f"T4_{tag}_external_by_source")
                savetable(pd.DataFrame(res["external_labelshift_by_source"]).T.round(4), f"T4b_{tag}_external_by_source_labelshift")
                savetable(pd.DataFrame(res["external_labelshift"]["per_class"]).round(4), f"T3b_{tag}_per_class_external_labelshift")
                plot_risk_coverage({"HAM10000 test": (sets["test"]["y"], sets["test"]["p_cal"]),
                                    "External": (sets["external"]["y"], sets["external"]["p_cal"]),
                                    "External + site-wise label-shift": (sets["external_labelshift"]["y"], sets["external_labelshift"]["p_cal"])},
                                   f"{tag}_with_labelshift")
                plot_perclass_f1({"HAM10000 test": pd.DataFrame(res["test"]["per_class"]),
                                  "External": pd.DataFrame(res["external"]["per_class"])}, tag)
                eff = explain_and_profile(tag, eval_model, sets)
                eff.update({"epochs_run": run["epochs_run"], "train_hours": round(run["train_hours"], 3),
                            "sec_per_epoch": round(run["sec_per_epoch"], 1), "peak_gpu_GB": round(run["peak_gpu_gb"], 2)})
                savetable(pd.DataFrame([eff]).set_index("model"), "T5_RoFD_efficiency"); rec["efficiency"] = eff
            m_t, m_e, m_l = res["test"]["metrics"], res["external"]["metrics"], res["external_labelshift"]["metrics"]
            print(f"[{tag}] TEST bal-acc {m_t['balanced_accuracy']:.4f} macro-F1 {m_t['macro_f1']:.4f} AUROC {m_t['macro_auroc']:.4f} | "
                  f"EXTERNAL bal-acc {m_e['balanced_accuracy']:.4f} macro-F1 {m_e['macro_f1']:.4f} AUROC {m_e['macro_auroc']:.4f} | "
                  f"EXTERNAL+LS bal-acc {m_l['balanced_accuracy']:.4f} macro-F1 {m_l['macro_f1']:.4f} acc {m_l['accuracy']:.4f} | "
                  f"beta {res['prior_beta']:.1f} T {res['temperature']:.2f}")
            SUMMARY["runs"][tag] = rec
            del model, eval_model
        except RuntimeError as e:
            if first and "bad-run guard" in str(e):
                write_json(SUMMARY, f"{OUT}/results_summary.json")
                shutil.make_archive(f"{WORK}/outputs_{RUN_NAME}", "zip", OUT); raise
            print(f"[{tag}] FAILED: {e!r}"); SUMMARY["runs"][tag] = {"variant": vname, "seed": seed, "error": repr(e)}
        except Exception as e:
            print(f"[{tag}] FAILED: {e!r}"); SUMMARY["runs"][tag] = {"variant": vname, "seed": seed, "error": repr(e)}
        TSM_STATE["on"] = False
        if not cfg["fov"]: use_fov_cache(True)
        write_json(SUMMARY, f"{OUT}/results_summary.json")
        for suf in ["_last.pt", "_best.pt"]:
            if os.path.exists(f"{CKPT_DIR}/{tag}{suf}"): os.remove(f"{CKPT_DIR}/{tag}{suf}")
        est_h = max(est_h or 0, (time.time() - t_run) / 3600 * 1.1)

# ============================ 11b. ABLATION TABLE + PAIRED SIGNIFICANCE (full vs each ablation, seed 42) ============================
ref = SEED_PROBS.get("RoFD", {}).get(ABL_SEEDS[0])
abl_rows, sig_rows = [], []
for vname in VARIANTS:
    rec = SUMMARY["runs"].get(f"{vname}_s{ABL_SEEDS[0]}")
    if not rec or "results" not in rec: continue
    row = {"variant": vname}
    for s in ["test", "external", "external_labelshift"]:
        for k in (["balanced_accuracy", "macro_f1"] if s == "external_labelshift" else ["balanced_accuracy", "macro_f1", "macro_auroc"]):
            row[f"{s}_{k}"] = rec["results"].get(s, {}).get("metrics", {}).get(k, np.nan)
    abl_rows.append(row)
    cur = SEED_PROBS.get(vname, {}).get(ABL_SEEDS[0])
    if vname != "RoFD" and ref is not None and cur is not None:
        for s, y, g in [("test", test_df["label"].values, test_df["group"].values), ("external", ext["label"].values, ext["group"].values)]:
            mc = mcnemar_test(y, ref[s], cur[s]); bd = paired_bootstrap_delta(y, ref[s], cur[s], g)
            sig_rows.append({"ablation": vname, "set": s, **mc,
                             **{k: (f"{v[0]:+.4f}, {v[1]:+.4f}" if isinstance(v, tuple) else round(v, 4)) for k, v in bd.items()}})
if abl_rows:
    abl_df = pd.DataFrame(abl_rows).set_index("variant")
    savetable(abl_df.round(4), "T9_ablation_seed42")
    if "RoFD" in abl_df.index:
        d = abl_df.drop(index="RoFD") - abl_df.loc["RoFD"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        for ax, s in zip(axes, ["test", "external"]):
            d[[f"{s}_balanced_accuracy", f"{s}_macro_f1", f"{s}_macro_auroc"]].rename(columns=lambda c: c.replace(f"{s}_", "")).plot(kind="barh", ax=ax)
            ax.axvline(0, color="k", lw=0.8); ax.set_title(f"Ablation minus full model ({'HAM10000 test' if s == 'test' else 'External'}); negative = component helps")
        plt.tight_layout(); savefig("F_ablation_deltas")
if sig_rows:
    savetable(pd.DataFrame(sig_rows).set_index(["ablation", "set"]), "T10_ablation_significance")
    SUMMARY["ablation_significance"] = sig_rows
write_json(SUMMARY, f"{OUT}/results_summary.json")

# ============================ 12. MULTI-SEED TABLES ============================
for vname in VARIANTS:
    e = seed_ensemble(vname)
    if e:
        ENS[vname] = e; SUMMARY.setdefault("ensembles", {})[vname] = e
if ENS:
    rows = []
    for vname, e in ENS.items():
        for s in ["test", "external", "external_labelshift"]:
            rows.append({"variant": f"{vname} (ensemble of {len(SEED_PROBS[vname])} seeds: {sorted(SEED_PROBS[vname])})", "set": s, **fmt_ci(e[s]["metrics"], e[s]["ci95"],
                         ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "mcc", "ece", "aurc", "acc@80"])})
    savetable(pd.DataFrame(rows).set_index(["variant", "set"]), "T8_RoFD_seed_ensembles_95CI")
write_json(SUMMARY, f"{OUT}/results_summary.json")
seed_df = seed_table(SUMMARY["runs"], "variant")
if len(seed_df):
    savetable(seed_df, "T6_RoFD_variants_mean_std_over_seeds")
    savetable(source_table(SUMMARY["runs"], "variant"), "T7_RoFD_external_by_source_mean_std")
    # ablation chart (means)
    mean_rows = []
    for tag, r in SUMMARY["runs"].items():
        if "results" in r:
            mean_rows.append({"variant": r["variant"], "set": "HAM10000 test", "balanced_accuracy": r["results"]["test"]["metrics"]["balanced_accuracy"],
                              "macro_f1": r["results"]["test"]["metrics"]["macro_f1"]})
            mean_rows.append({"variant": r["variant"], "set": "External", "balanced_accuracy": r["results"]["external"]["metrics"]["balanced_accuracy"],
                              "macro_f1": r["results"]["external"]["metrics"]["macro_f1"]})
    md = pd.DataFrame(mean_rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, met in zip(axes, ["balanced_accuracy", "macro_f1"]):
        g = md.groupby(["variant", "set"])[met].agg(["mean", "std"]).reset_index()
        piv_m = g.pivot(index="variant", columns="set", values="mean"); piv_s = g.pivot(index="variant", columns="set", values="std")
        piv_m.plot(kind="barh", xerr=piv_s, ax=ax, capsize=3); ax.set_title(f"{met.replace('_', ' ')} (mean ± std over seeds)"); ax.set_xlim(0, 1)
    plt.tight_layout(); savefig("F_RoFD_ablation_seeds")
full = [r for r in SUMMARY["runs"].values() if r.get("variant") == "RoFD" and "results" in r]
if len(full) >= 2 and abl_rows:
    nz = []
    for row in abl_rows:
        if row["variant"] == "RoFD": continue
        out = {"ablation": row["variant"]}
        for s in ["test", "external"]:
            for k in ["balanced_accuracy", "macro_f1", "macro_auroc"]:
                vals = np.array([r["results"][s]["metrics"].get(k, np.nan) for r in full], float); vals = vals[np.isfinite(vals)]
                mu, sd = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else np.nan
                d = row[f"{s}_{k}"] - mu
                out[f"{s}_{k}_delta_vs_full_mean"] = round(d, 4); out[f"{s}_{k}_full_seed_std"] = round(sd, 4)
                out[f"{s}_{k}_beyond_2std"] = bool(abs(d) > 2 * sd) if np.isfinite(sd) else None
        nz.append(out)
    savetable(pd.DataFrame(nz).set_index("ablation"), "T10b_ablation_vs_seed_variability")
    print("T10b: ablation minus full-model mean over seeds; 'beyond_2std' = difference larger than 2x the seed-to-seed std of the full model")
if SUMMARY["skipped"]:
    print("\nRuns skipped for time (re-run with these outputs attached to finish them):", SUMMARY["skipped"])
# ============================ FINAL: summary, all tables, one zip to download ============================
write_json(SUMMARY, f"{OUT}/results_summary.json")
print(f"Run: {RUN_NAME} | SPLIT HASH: {SPLIT_HASH} | seeds {SEEDS} | total session time {hours_used():.2f} h\n")
for f_ in sorted(os.listdir(f"{OUT}/tables")):
    if f_.startswith(("T6", "T7", "T8", "T9", "T10")):
        print(f"\n===== {f_} =====")
        display(pd.read_csv(f"{OUT}/tables/{f_}"))
zip_path = shutil.make_archive(f"{WORK}/outputs_{RUN_NAME}", "zip", OUT)
print("\nAll outputs zipped ->", zip_path)
print("Share with Claude: this zip (results_summary.json, tables/, predictions/, figures/).")
