# 🛰️ AI-Powered Network Quality Estimation (CNN + Streamlit)

## Overview
This project presents an intelligent system for **network quality estimation** using **Deep Learning (CNN)** applied to radio signals.

It transforms raw **I/Q signals** into spectrograms and classifies network quality into three levels:
- Poor
- Average
- Good

The solution is deployed through an **interactive Streamlit dashboard** with real-time simulation and visualization.

![Demo](assets/demo.gif)

---

## Objectives
- Analyze radio signals using signal processing techniques
- Convert signals into spectrograms (STFT)
- Apply CNN models for classification
- Provide real-time inference and visualization
- Compare multiple deep learning architectures

---

## Models Used

| Model | Accuracy | Description |
|---|---|---|
| CNN (Scratch) | ~93% | Custom lightweight CNN |
| VGG16 Fine-Tuned | ~93% | Transfer learning |
| MobileNetV2 Fine-Tuned | ~87% | Efficient architecture |

![Model comparison](assets/models.png)

---

## Features
- Real-time signal generation (SNR & modulation control)
- I/Q signal visualization
- Spectrogram generation (STFT 64×64)
- CNN-based classification with softmax probability display
- Dataset exploration (EDA)
- Model comparison dashboard
- Live inference mode

![Dataset exploration](assets/dataset.png)

---

## Training & Evaluation

Each architecture was trained and validated with tracked loss/accuracy curves to confirm convergence and avoid overfitting.

![Training curves](assets/training.png)

---

## Technologies & Tools
- Python
- Streamlit
- NumPy / Pandas
- Matplotlib / Seaborn
- SciPy
- Deep Learning (CNN, transfer learning)

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/KaouechMaram/CNN-NETWORK-QUALITY.git
cd CNN-NETWORK-QUALITY
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the dashboard
```bash
streamlit run dashboard_network_quality.py
```

The app opens automatically in your browser at `http://localhost:8501`.

---

## Author
**Maram Kaouech** — Data Science & AI Engineering Student | BI Graduate
[LinkedIn](https://www.linkedin.com/in/maramkaouech-aa05aa317/)
