# 🔐 IoT Security IDS: GRU-CNN + SUCMO Algorithm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1N9QzkHTVEAmIp3uoP12qG3rzQLEAbbm8?usp=sharing)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://grucnnsucmoiotsecurity-aquib.streamlit.app/)

> **Paper Implementation:** *"Advances to IoT security using a GRU-CNN deep learning model trained on SUCMO algorithm"*
> Scientific Reports (2025) 15:16485 · [DOI: 10.1038/s41598-025-99574-9](https://doi.org/10.1038/s41598-025-99574-9)

---

## 📋 Overview

This repository implements the complete pipeline from the paper:

| Component | Description | Paper Section |
|-----------|-------------|---------------|
| **CNN** | Spatial feature extraction from network traffic | Table 3 |
| **GRU** | Temporal dependency capture for event sequences | Table 4 |
| **SUCMO** | Self-Upgraded Cat and Mouse Optimization for hyperparameter tuning | Eq. 1–15 |
| **Feature Extraction** | 8 statistical features (mean, median, SD, mode, min, max, skewness, kurtosis) | Feature Extraction Section |
| **Evaluation** | Accuracy, Precision, Sensitivity, Specificity, F1, MCC, FPR, FNR, NPV | Result & Discussion |

---

## 🏗️ Model Architecture

### CNN Branch (Table 3 — Spatial Features)
```
Input → Conv2D(30, 1×1, ReLU) → MaxPool(1×1)
      → Conv2D(15, 1×1, ReLU) → MaxPool(1×1)
      → Dropout(0.2) → Flatten
      → Dense(128, ReLU) → Dense(64, ReLU)
      → Dense(n_classes, Softmax)
```

### GRU Branch (Table 4 — Temporal Dependencies)
```
Input → GRU(100, ReLU) → Dense(50, ReLU)
      → Dense(30, ReLU) → Dense(10, ReLU)
      → Dense(n_classes, Softmax)
Optimizer: RMSprop | Loss: sparse_categorical_crossentropy | Epochs: 50
```

### Hybrid Combination
```
Hybrid_Output = Average([CNN_Output, GRU_Output])
```

---

## 🐱🐭 SUCMO Algorithm

**Self-Upgraded Cat and Mouse Based Optimizer** enhances CMBO with two scaling factors:

```python
# CMBO baseline (Eq. 11):
if J_new < J_old: update mouse

# SUCMO upgrade:
if J_new * ra1 < J_old: update  # Eq. 12 — ra1 = 1.25
if J_new * ra2 < J_old: update  # Eq. 13 — ra2 = 1.75
```

Key equations implemented:
- **Eq. 1** — Population initialization matrix Z
- **Eq. 2** — Objective function: `obF = min(err)`
- **Eq. 3–4** — Sorted population matrix Zr
- **Eq. 5** — Mice selection (better solutions)
- **Eq. 6** — Cat selection (worse solutions)
- **Eq. 7–8** — Cat position update (global search)
- **Eq. 9** — H matrix formation
- **Eq. 10–13** — Mouse position update (SUCMO enhancement)

---

## 📊 Datasets

| Dataset | Instances | Features | Classes | Description |
|---------|-----------|----------|---------|-------------|
| **UNSW-NB15** | 120 | 18 | 2 | Normal vs DoS Attack |
| **BoT-IoT** | 2000 | 23 | 9 | Normal + 8 attack categories |

Attack categories in BoT-IoT: Analysis, Backdoor, DoS, Exploits, Fuzzers, Reconnaissance, ShellCode, Worms

---

## 📈 Results (from Paper)

### Table 5 — UNSW-NB15

| Method | Accuracy | Precision | F-measure | FPR |
|--------|----------|-----------|-----------|-----|
| SVM | 0.8812 | 0.8459 | 0.9157 | 0.3329 |
| ANN | 0.8986 | 0.8657 | 0.9272 | 0.2836 |
| CNN | 0.9177 | 0.8884 | 0.9401 | 0.2296 |
| GRU-CNN | 0.9177 | 0.9177 | 0.9177 | 0.0823 |
| **Hybrid+SUCMO** | **0.9337** | **0.9094** | **0.9369** | **0.0019** |

### Table 8 — Comparison with Latest IDS

| Model | Accuracy |
|-------|----------|
| MLP | 84.24% |
| Decision Trees | 90.74% |
| DNN | 88.00% |
| SVM | 82.11% |
| RNN | 91.11% |
| **Proposed** | **93.36%** |

---

## 🚀 Quick Start

### 1. Google Colab (Recommended — No Setup Required)

Click the badge above or open:
```
GRU_CNN_SUCMO_IoT_Security.ipynb
```

The notebook runs end-to-end in ~5 minutes on a free Colab GPU.

### 2. Local Installation

```bash
git clone https://github.com/YOUR_USERNAME/gru-cnn-sucmo-iot-ids.git
cd gru-cnn-sucmo-iot-ids
pip install -r requirements.txt
```

Note: `tensorflow` is intentionally not included in deployment requirements because Streamlit Cloud currently runs Python 3.14, where stable TensorFlow wheels may be unavailable. The Streamlit app in this repo uses a NumPy-based training demo and runs without TensorFlow.

### 3. Run Streamlit GUI

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## 🖥️ Streamlit GUI Features

| Tab | Description |
|-----|-------------|
| **📊 Dataset Explorer** | Visualize UNSW-NB15 and BoT-IoT distributions |
| **🐱🐭 SUCMO Algorithm** | Interactive SUCMO demo with convergence plot |
| **🏋️ Train & Evaluate** | Full training pipeline with all paper metrics |
| **📈 Visualizations** | Reproduce all paper figures (Fig 3, 4, 5, 6, Tables 5, 6, 7, 8) |
| **🔍 Predict Single Sample** | Enter network traffic features → get attack prediction |
| **📋 Paper Summary** | Full paper overview with architecture tables |

---

## 📁 Repository Structure

```
gru-cnn-sucmo-iot-ids/
│
├── GRU_CNN_SUCMO_IoT_Security.ipynb   # Google Colab notebook
├── app.py                              # Streamlit GUI application
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

---

## 🔧 Configurable Parameters (GUI Sidebar)

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| Dataset | UNSW-NB15 | Both | Dataset selection |
| Learning % | 80% | 60–90% | Train/test split |
| Epochs | 50 | 10–100 | Paper default: 50 |
| Pop Size | 15 | 5–30 | SUCMO: search agents |
| Max Iterations | 30 | 10–100 | SUCMO: stopping criterion |
| ra1 | 1.25 | 1.0–2.0 | SUCMO Eq. 12 scaling factor |
| ra2 | 1.75 | 1.0–3.0 | SUCMO Eq. 13 scaling factor |

---

## 📚 Citation

```bibtex
@article{sagu2025iot,
  title={Advances to IoT security using a GRU-CNN deep learning model trained on SUCMO algorithm},
  author={Sagu, Amit and Gill, Nasib Singh and Gulia, Preeti and Alduaiji, Noha and
          Shukla, Piyush Kumar and Shah, Mohd Asif},
  journal={Scientific Reports},
  volume={15},
  pages={16485},
  year={2025},
  doi={10.1038/s41598-025-99574-9}
}
```

---

## 🔐 License

MIT License — free to use for academic and research purposes.
