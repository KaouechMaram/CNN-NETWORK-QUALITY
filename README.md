# 🛰️ AI-Powered Network Quality Estimation (CNN + Streamlit)

## 🌍 Overview
This project presents an intelligent system for **network quality estimation** using **Deep Learning (CNN)** applied to radio signals.

It transforms raw **I/Q signals** into spectrograms and classifies network quality into:
- 🔴 Poor  
- 🟡 Average  
- 🟢 Good  

The solution is deployed through an **interactive Streamlit dashboard** with real-time simulation and visualization.

---

## 🎯 Objectives
- 📡 Analyze radio signals using signal processing techniques  
- 🎨 Convert signals into spectrograms (STFT)  
- 🧠 Apply CNN models for classification  
- ⚡ Provide real-time inference and visualization  
- 📊 Compare multiple deep learning architectures  

---

## 🧠 Models Used

| Model | Accuracy | Description |
|------|---------|------------|
| 🥇 CNN (Scratch) | ~93% | Custom lightweight CNN |
| 🥈 VGG16 Fine-Tuned | ~93% | Transfer learning |
| 🥉 MobileNetV2 | ~87% | Efficient architecture |

---

## ⚙️ Features
- 🎛️ Real-time signal generation (SNR & modulation control)
- 📈 I/Q signal visualization
- 🎨 Spectrogram generation (STFT 64×64)
- 🧠 CNN-based classification
- 🔮 Softmax probability display
- 📊 Dataset exploration (EDA)
- 🏆 Model comparison dashboard
- 📡 Live inference mode

---

## 🧪 Technologies & Tools
- Python
- Streamlit
- NumPy / Pandas
- Matplotlib / Seaborn
- SciPy
- Deep Learning (CNN)

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/KaouechMaram/cnn-network-quality.git
cd cnn-network-quality