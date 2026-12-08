# RoFD — Robust Foundation-model Dermoscopy Framework

GitHub-ready source export from the supplied research notebook **`abida-bano-2 (2).ipynb`**.

This repository preserves the main RoFD-final experiment, completion/recovery code, dataset inspection, and baseline-comparison code. It is a source-code package—not a claim that every experiment has been rerun or that all reported results have been independently reproduced.

## Repository structure

```text
RoFD-GitHub-Ready/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE_PLACEHOLDER.txt
├── notebooks/
│   └── RoFD_GitHub_Ready.ipynb
├── scripts/
│   ├── 00_dataset_inspection.py
│   ├── 01_rofd_final.py
│   ├── 02_recover_previous_outputs.py
│   ├── 03_rofd_completion_run.py
│   └── 04_rofd_baseline_comparison.py
└── docs/
    ├── EXECUTION_ORDER.md
    └── REPRODUCIBILITY_NOTES.md
```

## Research overview

RoFD is a dermoscopic skin-lesion classification framework built around a DINOv2 ViT-B/14 visual encoder. The supplied final implementation includes dermoscopic field-of-view preprocessing, hair removal, Shades-of-Gray colour normalisation, a clinical metadata branch, Fourier Amplitude Style Mixing (FASM), Token-Statistics Mixing (TSM), LP-FT/layer-wise fine-tuning, and reliability-oriented evaluation components. The code also contains a separate baseline comparison workflow.

The seven HAM10000 label codes used by the implementation are `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`.

## Important: environment and data

The experiment code was authored for **Kaggle Notebooks** and expects Kaggle-mounted datasets and GPU resources. It is not a turnkey CPU script. The notebook comments identify these Kaggle inputs:

- `kmader/skin-cancer-mnist-ham10000`
- `salviohexia/isic-2019-skin-lesion-images-for-classification`

Attach the datasets to your Kaggle notebook. The scripts search `/kaggle/input` by default and write outputs under `/kaggle/working`. If running outside Kaggle, edit the path configuration in the relevant script and provide the same directory structure/metadata files expected by the code.

The proposed model and baseline workflows download/use pretrained model weights and may require internet access. GPU memory, GPU quota, runtime, and checkpoint storage are substantial considerations. The original code comments mention Kaggle dual-T4 settings and multi-hour runs; actual runtime varies.

## Recommended execution order

Read [`docs/EXECUTION_ORDER.md`](docs/EXECUTION_ORDER.md) before running anything.

1. Run `00_dataset_inspection.py` as a single Kaggle cell to inspect available datasets and environment.
2. Run `01_rofd_final.py` for the primary RoFD-final experiment.
3. If a run is interrupted or outputs need checking, use `02_recover_previous_outputs.py`.
4. Use `03_rofd_completion_run.py` only for the completion workflow described in its source comments and after checking which runs/checkpoints already exist.
5. Run `04_rofd_baseline_comparison.py` for the baseline comparison workflow.

**Do not blindly run every script sequentially.** The main, completion, and baseline scripts are long-running experiment cells with overlapping configuration and output paths. Follow their in-code `RUN_PART`, `GPU_HOURS_LEFT`, checkpoint, and run-state instructions. Back up outputs before reruns.

## Running on Kaggle

For each experiment script:

1. Create a Kaggle Notebook with GPU enabled.
2. Attach the two datasets listed above.
3. Enable internet if pretrained weights need to be downloaded.
4. Open the corresponding `.py` file and paste its full contents into one notebook code cell (the original code is designed to run as a single cell), or use the exported notebook as a source reference.
5. Review and set the configuration values at the beginning of the script, especially paths, run-part controls, and GPU-hour budget.
6. Save a Kaggle notebook version so outputs persist; the original code explicitly warns that interactive-session files may be lost after disconnects.
7. Download the generated output ZIP from `/kaggle/working` and retain it with the experiment logs.

## Dependencies

`requirements.txt` lists the principal Python packages detected from the source code. For reproducibility, use a compatible PyTorch/torchvision build for the Kaggle CUDA runtime rather than blindly upgrading PyTorch. See the dependency notes in `docs/REPRODUCIBILITY_NOTES.md`.

## Outputs

The experiment code is designed to create a results directory containing some combination of:

- `results_summary.json`
- `tables/`
- `figures/`
- `predictions/`
- checkpoints and intermediate caches (depending on the run)

The actual contents depend on which stages completed successfully. Preserve the original run logs and summary JSON with every result package.

## Scientific integrity and reporting

- Do not describe incomplete runs as completed.
- Do not report a three-seed mean when fewer than three seeds completed.
- Keep the final model version, split hash, seeds, and preprocessing configuration consistent across comparisons.
- Treat internal and external test sets separately; do not fit calibration/adaptation using evaluation labels unless the protocol explicitly permits it and is transparently reported.
- Report actual executed results only. The source notebook includes multiple development and completion stages; this export intentionally excludes older development variants where a later RoFD-final implementation is present.
- Inspect the generated tables and prediction files before preparing a manuscript.

## Citation and license

No publication citation or software license was inferred or invented from the notebook. Add the correct paper citation and choose a license only after the authors confirm the preferred terms. Until then, this repository is marked as unlicensed; all rights remain with the copyright holder.
