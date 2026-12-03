# Fine-tuned language models predicting acute kidney injury from structured data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24789315.svg)](https://doi.org/10.5281/zenodo.24789315)

Analysis code for:

> Marahrens B, Dettenborn J, Safi W, Ritter O, Patschan D, Erfurt S. *Fine-Tuned Language Models Predicting Acute
> Kidney Injury from Structured Data.* Kidney International Reports (submitted).

Three small open-weight language models (TinyLlama-1.1B, Qwen2.5-1.5B, SmolLM2-1.7B) were fine-tuned with LoRA to
answer “yes” or “no” for acute kidney injury (AKI) from serialized structured data. They were compared with spline
logistic regression, XGBoost and random forest in a single-centre hospital cohort (Cohort A), a multi-database ICU
cohort harmonized with reprodICU (Cohort B: MIMIC-III, MIMIC-IV, eICU-CRD) and a semi-synthetic simulation.
All training and inference ran on one 8-GB consumer GPU.

## Data and models are not included

* **Cohort A** (University Clinics Brandenburg) cannot be shared publicly (ethics committee of the county of
  Brandenburg; German data protection law).
* **Cohort B** is derived from MIMIC-III, MIMIC-IV and eICU-CRD, available to credentialed users on
  [PhysioNet](https://physionet.org) and harmonized with [reprodICU](https://github.com/CUB-CORR/reprodICU).
* **Fine-tuned adapters** trained on Cohort B will be deposited on PhysioNet under the PhysioNet Credentialed Health
  Data License (the link will be added here once available). Adapters trained on Cohort A are available on request.

The repository contains code only; `.gitignore` excludes data, results and model weights.

## Structure

| Folder | Content |
|---|---|
| `pipeline/` | Cohort construction, text serialization, LoRA fine-tuning, inference, simulation (GPU) |
| `analysis/` | `analysis.py`: all statistics, tables and figures of the manuscript (CPU, ~25 min); `figure_s3_flow.py` and `figure_s1a_flow_cohortA.py` (participant flow, Supplementary Figure S1) |

Key pipeline scripts:

| Step | Script |
|---|---|
| Cohort A text (English serialization of 20 admission variables) | `build_cohortA_text_en.py` |
| Cohort A fine-tuning and inference | `train_aki_cohortA_en.py`, `run_cohortA_en.sh` |
| Cohort B with 24-hour landmark, KDIGO creatinine criteria, one ICU stay per patient | `build_reprodicu_landmark_cohort.py` |
| Cohort B serialization and splits | `prepare_reprodicu_lm_data.py` |
| LoRA training and deterministic inference with P(yes) | `aki_validation_extra.py` |
| GPU queues of the Cohort B and validation runs | `run_lm.sh`, `run_lm2.sh`, `run_lm3.sh` |
| Simulation parameters estimated on the Cohort B training set | `estimate_sim_params_v6.py` |
| Simulated data (3 sizes × 3 prevalences × 3 replicates) | `simulate_scaling_data_v6.py` |
| Simulation training/inference and synthetic-to-real transfer (GPU queue) | `run_sim_v6.sh` |
| Zero-shot probe on synthetic cases | `make_zeroshot_synthetic.py`, `run_zeroshot_v6.sh` |

`pipeline/earlier_simulation_versions/` contains simulation versions 1–5, which were based on an earlier extraction of
Cohort B and are not reported in the manuscript.

## Reproduction

```bash
conda create -n aki python=3.10 && conda activate aki
pip install -r requirements.txt
# 1. run reprodICU on MIMIC-III, MIMIC-IV and eICU-CRD (credentialed PhysioNet access required)
# 2. replace /path/to/project in the scripts with your local paths
bash pipeline/run_cohortA_en.sh          # Cohort A (data not public)
python pipeline/build_reprodicu_landmark_cohort.py
python pipeline/prepare_reprodicu_lm_data.py
bash pipeline/run_lm.sh && bash pipeline/run_lm2.sh && bash pipeline/run_lm3.sh
python pipeline/estimate_sim_params_v6.py && bash pipeline/run_sim_v6.sh && bash pipeline/run_zeroshot_v6.sh
python analysis/analysis.py
python analysis/figure_s3_flow.py           # Supplementary Figure S1b (Cohort B flow)
python analysis/figure_s1a_flow_cohortA.py  # Supplementary Figure S1a (Cohort A flow)
```

The synthetic-to-real step (E1) in `run_lm.sh` and the synthetic zero-shot step in `run_lm2.sh` used adapters and data
of an earlier simulation version; they are superseded by `run_sim_v6.sh` and `run_zeroshot_v6.sh`, whose outputs are
used in the manuscript.

Absolute paths of the analysis workstation were replaced by `/path/to/project`. Some earlier simulation scripts contain
German code comments from the original development.

## How to cite

Please cite the article above. To cite this code, use the archived release on Zenodo:

* Version used in the submitted manuscript (v1.0.0): https://doi.org/10.5281/zenodo.24789316
* All versions (always resolves to the latest): https://doi.org/10.5281/zenodo.24789315

GitHub's "Cite this repository" button uses `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). Data and models are subject to the licenses of their sources.
