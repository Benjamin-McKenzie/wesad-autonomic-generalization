# WESAD: Wearable Stress Detection with Statistical and Deep Learning Models

## Overview

This project investigates whether wrist-worn physiological signals can distinguish periods of psychological stress from non-stress conditions. Using the [Wearable Stress and Affect Detection (WESAD) dataset](https://doi.org/10.1145/3242969.3242985), I compare a statistical baseline built from engineered signal features with a multimodal 1D convolutional neural network trained on raw physiological signals.

The goal is to examine how these approaches generalize to participants not seen during training, rather than simply maximizing performance on randomly held-out windows.

## Dataset

The project uses the wrist-worn Empatica E4 signals from WESAD, a multimodal dataset introduced by Schmidt et al. (2018).

Four signal modalities are used:

| Signal | Sampling rate | Description |
|---|---:|---|
| BVP | 64 Hz | Blood volume pulse |
| ACC | 32 Hz | Three-axis acceleration |
| EDA | 4 Hz | Electrodermal activity |
| TEMP | 4 Hz | Skin temperature |

The original dataset includes 15 participants used in this project (S2–S17, excluding S12).

### Target definition and preprocessing

The task is formulated as binary classification:

- **Stress (1):** Stress condition.
- **Non-stress (0):** Baseline and amusement conditions.

Transition/unlabeled periods, meditation periods, and other unused labels are excluded.

Signals are segmented into 30-second windows with 50% overlap. Windows are retained when at least 90% of their samples correspond to a single target condition.

The resulting dataset contains **2,140 windows**:

- 1,498 non-stress windows
- 642 stress windows

## Modeling approach

Two models are compared.

### 1. Logistic Generalized Additive Model (GAM)

A logistic GAM serves as the statistical baseline. It uses 20 engineered features extracted from the four signal modalities.

Feature scaling is fitted independently within each training fold to avoid information leakage from the held-out participant.

### 2. Multimodal 1D CNN

The deep learning model uses separate 1D convolutional branches for BVP, ACC, EDA, and temperature. The learned modality-specific representations are concatenated and passed to a classification head.

The network has 19,809 trainable parameters. Signal normalization and class weighting are determined using training data within each fold.

## Evaluation

Both models use **leave-one-subject-out (LOSO) cross-validation**. In each fold, one participant is held out for evaluation while the remaining participants are used for training.

This evaluation design tests generalization across participants rather than across randomly split windows from the same individuals.

### Aggregate results

The table reports the mean and standard deviation of participant-level metrics across the 15 held-out participants.

| Metric | Logistic GAM | Multimodal CNN |
|---|---:|---:|
| Balanced accuracy | 0.723 ± 0.204 | 0.735 ± 0.172 |
| F1 score | 0.570 ± 0.336 | 0.610 ± 0.271 |
| AUROC | 0.810 ± 0.271 | 0.849 ± 0.211 |

The CNN achieves modestly higher aggregate performance across all three metrics. However, the difference is not uniform across participants: the GAM achieves higher balanced accuracy and F1 on 10 of the 15 held-out participants.

These results suggest that the CNN's aggregate advantage is concentrated in certain participants, while substantial between-participant variability remains for both approaches. The results should not be interpreted as evidence of statistically significant superiority.

## Results and visualizations

### Participant-level model performance

![CNN participant performance](figures/cnn_participant_performance.png)

![Participant-level model differences](figures/participant_model_differences.png)

### Signal and dataset exploration

![Example wrist signals](figures/wrist_signal_example.png)

![Participant label distribution](figures/participant_label_distribution.png)

### Prediction exports

Out-of-fold predictions are available for both models:

- `results/gam_loso_predictions.csv`
- `results/cnn_loso_predictions.csv`

Each file contains the participant identifier, window start and end times, actual label, predicted label, and predicted stress probability.

Both files contain 2,140 predictions. Their window identifiers and actual labels were checked to confirm that the model outputs are directly comparable.

## Limitations

- **Limited participant sample:** Evaluation includes 15 participants, so estimates of generalization remain uncertain.
- **Controlled setting:** WESAD was collected under a structured experimental protocol and may not represent everyday conditions.
- **Target definition:** Baseline and amusement are combined into a single non-stress class. This simplifies the classification task and does not capture the full range of affective states.
- **No external validation:** Both models are evaluated on participants from the same dataset and collection protocol.
- **Participant variability:** Performance differs substantially across held-out participants, highlighting the difficulty of generalizing physiological models across individuals.

This project is an exploratory modeling comparison, not a clinically validated stress detection system.

## Repository structure

```text
wesad-autonomic-generalization/
├── data/
│   ├── raw/
│   └── processed/
├── figures/
├── notebooks/
│   ├── signal_exploration.ipynb
│   ├── signal_characterization.ipynb
│   ├── preprocessing_validation.ipynb
│   ├── logistic_gam.ipynb
│   └── multimodal_cnn.ipynb
├── results/
│   ├── gam_loso_predictions.csv
│   └── cnn_loso_predictions.csv
├── scripts/
│   └── inspect_wesad.py
├── .gitignore
└── requirements.txt
```

Dataset files are not included in this repository.

## Reproducibility

### Requirements

The project uses Python, pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn, PyGAM, and PyTorch.

Install dependencies in a virtual environment:

```bash
pip install -r requirements.txt
```

### Data setup

Obtain the WESAD dataset from the [official dataset page](https://ubicomp.eti.uni-siegen.de/home/datasets/icmi18/) and place the extracted dataset under:

```text
data/raw/WESAD/
```

The notebooks expect the processed window file at:

```text
data/processed/all_extracted_windows.pkl
```

This file is generated and saved by `signal_characterization.ipynb` (cell 56). The validation and modeling notebooks load this processed file.

### Notebook workflow

Run the notebooks in the following order:

1. `signal_exploration.ipynb` — Explore the wrist signals and participant label distributions.
2. `signal_characterization.ipynb` — Characterize signals, construct the windowed dataset, and save the processed windows.
3. `preprocessing_validation.ipynb` — Validate the extracted windows and preprocessing assumptions.
4. `logistic_gam.ipynb` — Train and evaluate the statistical baseline using LOSO cross-validation.
5. `multimodal_cnn.ipynb` — Train and evaluate the multimodal CNN using LOSO cross-validation and compare model predictions.

The prediction CSVs in `results/` are exported from the corresponding model notebooks.

## References

Schmidt, P., Reiss, A., Dürichen, R., Marberger, C., & Van Laerhoven, K. (2018). *Introducing WESAD, a multimodal dataset for wearable stress and affect detection*. Proceedings of the 20th ACM International Conference on Multimodal Interaction (ICMI '18), 400–408. https://doi.org/10.1145/3242969.3242985
