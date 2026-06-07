# 🐱🐶 Cats vs Dogs CNN Classifier

> A custom convolutional neural network built from scratch to classify cat and dog images — covering data augmentation, multi-layer convolutions, and single-image prediction.

---

## 📌 Project Overview

This project trains a CNN from the ground up on the public Cats vs Dogs filtered dataset. Instead of relying on pretrained weights, the network learns image features directly from labeled training data using convolutional and pooling layers.

This lab is the foundation for understanding CNNs before applying transfer learning in the next lab.

---

## 📊 Dataset at a Glance

| Property | Value |
|---|---|
| Dataset | Cats vs Dogs (filtered subset) |
| Classes | 2 (Cat, Dog) |
| Input Shape | 150×150 RGB images |
| Source | Public Kaggle / TF dataset |

---

## 🔍 What This Lab Demonstrates

| Concept | Implementation |
|---|---|
| Dataset download | Public filtered Cats vs Dogs dataset |
| Image preprocessing | Rescaling, resizing to 150×150 |
| Data augmentation | Random flips, rotations, zoom |
| CNN architecture | 4× Conv2D + MaxPooling2D blocks |
| Classifier head | Dense(512, ReLU) → Dense(2, Softmax) |
| Optimizer | SGD with momentum |
| Evaluation | Validation accuracy per epoch |
| Prediction | Single-image inference helper |

---

## 🏗️ Model Architecture

```text
Conv2D(32, 3×3, ReLU) → MaxPooling2D(2×2)
Conv2D(64, 3×3, ReLU) → MaxPooling2D(2×2)
Conv2D(128, 3×3, ReLU) → MaxPooling2D(2×2)
Conv2D(128, 3×3, ReLU) → MaxPooling2D(2×2)
    ↓
Flatten
Dense(512, ReLU)
Dense(2, Softmax)
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Core language |
| TensorFlow / Keras | Model building and training |
| ImageDataGenerator | Augmentation and batching |
| NumPy | Array operations |
| Matplotlib | Visualization |

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/sainathac/cats-vs-dogs-cnn-classifier.git
cd cats-vs-dogs-cnn-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the lab
```bash
python src/main.py
```

> The script downloads the dataset automatically on first run.

---

## 📚 Part of the Deep Learning Lab Series

This is **Lab 4 of 6** in a TensorFlow/Keras deep learning learning series:

1. [Neural Network From Scratch](https://github.com/sainathac/neural-network-from-scratch)
2. [MNIST Digit Classifier](https://github.com/sainathac/mnist-digit-classifier)
3. [Fashion-MNIST Model Lifecycle](https://github.com/sainathac/fashion-mnist-model-lifecycle)
4. **[Cats vs Dogs CNN Classifier](https://github.com/sainathac/cats-vs-dogs-cnn-classifier)** ← You are here
5. [VGG16 Transfer Learning Classifier](https://github.com/sainathac/vgg16-transfer-learning-classifier)
6. [IMDB Sentiment RNN](https://github.com/sainathac/imdb-sentiment-rnn)

---

## 👤 Author

**Sainatha C**
AI Automation & RPA Engineer | Data Science Practitioner

[![GitHub](https://img.shields.io/badge/GitHub-sainathac-181717?logo=github)](https://github.com/sainathac)

