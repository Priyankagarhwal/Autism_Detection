# Autism Detection Using EEG and M-CHAT (GAM-Net and GAM-Net-M)

## 📌 Project Overview

This project explores early autism spectrum disorder (ASD) screening using EEG-derived statistical features and M-CHAT behavioural questionnaire responses from the **same child**. It combines a graph neural network over the EEG electrodes, a tokenized M-CHAT branch and a fusion layer, together with class-consistent synthetic data augmentation created only inside each training fold.

The repository contains two versions of the model:

| Notebook | Model | Fusion layer |
|---|---|---|
| `GAM_Net_M_Mamba_pipeline.ipynb` | **GAM-Net-M** (main model of the paper) | Bidirectional **Mamba** (selective state space) layers |
| `Autism_synthetic_pipeline.ipynb` | **GAM-Net** (earlier baseline) | Cross-attention + self-attention |

Both are evaluated with Leave-One-Subject-Out (LOSO) cross-validation on 28 real children, repeated over 10 random seeds.

**Note:** This is an experimental research prototype, not a medical diagnostic tool.

## 📊 Results (28 real children, LOSO, 10 seeds)

| Metric | GAM-Net (attention) | GAM-Net-M (Mamba) |
|---|---|---|
| Mean accuracy (%) | 86.4 ± 3.8 | **88.2 ± 2.3** |
| Mean AUC | 0.915 ± 0.033 | **0.953 ± 0.019** |
| Ensemble accuracy (%) | 89.3 | 89.3 |
| Ensemble AUC | 0.954 | **0.979** |
| Ensemble sensitivity (%) | 93.3 | 86.7 |
| Ensemble specificity (%) | 84.6 | 92.3 |
| Trainable parameters | 13,569 | 22,273 |

Majority-class baseline: 53.6%. Without synthetic augmentation, GAM-Net-M reached 72.5% mean accuracy.
Paired Wilcoxon test across the 10 seeds: AUC difference p = 0.027 (significant), accuracy difference p = 0.406 (not significant).
These are preliminary, internal-validation results on one small dataset.

<p align="center">
  <img src="results/gamnet_m_roc.png" width="45%">
  <img src="results/gamnet_m_confusion.png" width="45%">
</p>

<p align="center">
  <img src="results/compare_seeds.png" width="90%">
</p>

More figures are in the `results/` folder.

## 🧠 GAM-Net-M Architecture

```text
EEG features (8 channels × 3)          M-CHAT answers (23 yes/no)
          |                                      |
   Robust scaling                        Feature tokenizer
          |                              (one token per question)
   Brain graph (8 × 8)                           |
          |                                      |
   Graph conv × 2                                |
          |                                      |
          +----------> Fusion BiMamba <----------+
                 reads [answers, electrodes] both ways
                              |
                       Mixing BiMamba
                              |
                  Mean pool + classifier
                              |
                 ASD risk score (0 to 1, cut-off 0.5)
```

1. **EEG features:** coefficient of variation, entropy and skewness of eight EEG channels, scaled with a robust scaler.
2. **Graph encoder:** each electrode is a node; edge weights come from the Pearson correlation of electrode features; two graph convolution layers.
3. **M-CHAT tokenizer:** each of the 23 answers becomes a learned 32-dimensional token (FT-Transformer style).
4. **Fusion BiMamba:** the 23 answer tokens and 8 electrode embeddings are read as one 31-token sequence, forwards and backwards.
5. **Mixing BiMamba:** lets the 8 fused electrode embeddings share information.
6. **Classifier:** mean pooling, two small linear layers and a sigmoid give the ASD risk score.

The Mamba layer is written in plain PyTorch (no `mamba-ssm` library needed), with a state size of 8 and a convolution width of 4.

## 📂 Dataset

Public dataset: *A Multi-Modal Dataset of EEG Signals and M-CHAT Assessments for Autism Spectrum Disorder Detection*, Peya et al., Mendeley Data, V1 (2025), DOI: [10.17632/4zdf2h8rzw.1](https://doi.org/10.17632/4zdf2h8rzw.1).

- 28 children (15 ASD, 13 typically developing controls), both modalities from the same children
- 8 EEG channels × 3 features (CV, entropy, skewness) = 24 values per child
- 23 M-CHAT answers per child

The dataset is **not** included in this repository. Download the zip from Mendeley Data. The notebook expects `A_Multi-Modal_Dataset_of_EEG_Signals_and_M-CHAT_As.zip` (it asks you to upload it in Colab) or an extracted folder with this structure:

```text
dataset/
├── Extracted Features/
│   ├── Coefficient Of Variation.csv
│   ├── Entropy.csv
│   └── Skewness.csv
└── Raw Data/
    ├── Raw ASD Data/
    │   └── Behavioral Data/
    │       └── ASD-M-CHAT.csv
    └── Raw Control Data/
        └── Behavioral Data/
            └── CTRL-M-CHAT.csv
```

## 🔬 Synthetic Data Augmentation (leak-free)

- Two real training children of the **same class** are blended; the synthetic sample keeps their label.
- EEG features: λ·a + (1−λ)·b plus noise of about 5% of the robust spread.
- M-CHAT answers: each answer is copied from one of the two parents (stays 0 or 1).
- Five synthetic samples per real training child (27 real + 135 synthetic per fold).
- Generated **only inside each training fold**; the held-out child is never used.

## 🚀 How to Run

### Option 1: Google Colab (recommended)

1. Open `GAM_Net_M_Mamba_pipeline.ipynb` in Google Colab (on GitHub, open the file and use *Open in Colab*, or upload it at colab.research.google.com).
2. Optional: `Runtime > Change runtime type > T4 GPU`.
3. Run the cells in order. When Cell 2 asks, upload the dataset zip.
4. Cells 1–5 load the data and the GAM-Net baseline (saved risk scores are used by default, `RUN_BASELINE = False`).
5. Cells M1–M2 build and train GAM-Net-M over 10 seeds (about 45 minutes). For a quick check, set `SEEDS = [0, 1, 2]` in Cell 5.
6. Cell M3 compares both models. Cells M4, A and B draw all figures from the saved risk scores in a few seconds, without training.

### Option 2: Local Jupyter

```bash
pip install -r requirements.txt
jupyter notebook GAM_Net_M_Mamba_pipeline.ipynb
```

Put the dataset zip (or the extracted folder) next to the notebook. Two lines are Colab-specific: the `files.upload()` prompt (only used if the dataset is not found) and the `files.download(...)` lines at the end of Cell B, which can be skipped locally. The figures are still saved as PNG files.

## 📁 Project Structure

```text
Autism_Detection/
├── GAM_Net_M_Mamba_pipeline.ipynb    # GAM-Net-M (Mamba) — main model
├── Autism_synthetic_pipeline.ipynb   # GAM-Net (attention) — earlier baseline
├── requirements.txt
├── results/
│   ├── gamnet_m_roc.png
│   ├── gamnet_m_confusion.png
│   ├── compare_roc.png
│   ├── compare_seeds.png
│   └── compare_confusion.png
└── README.md
```

## ⚠️ Limitations

- Only 28 real children; one child changes accuracy by 3.6 points.
- Results are internal validation on one public dataset; external validation is needed.
- Each electrode is described by only three features.
- The separate contribution of each modality has not yet been measured.
- A permutation test is still planned.

## 🔮 Future Work

- Permutation test to confirm the results are not due to chance.
- EEG-only and M-CHAT-only ablations.
- Apply GAM-Net-M to raw EEG split into short windows.
- Validation on children from other hospitals and explanations for clinicians.

## ⚕️ Disclaimer

This project is intended for educational and research purposes only. It is not intended to diagnose autism, provide medical advice, or replace professional clinical assessment.

## 👩‍💻 Authors

Chhaya Chaudhary, Aparna Kumari, Priyanka Garhwal, Pratishtha Verma
Department of Computer Engineering, National Institute of Technology Kurukshetra, Haryana, India
