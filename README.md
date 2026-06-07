# Cats vs Dogs CNN Classifier

A custom CNN for cats vs dogs image classification using TensorFlow/Keras, image augmentation, convolutional layers, pooling, and prediction helpers.

## Overview

This lab trains a convolutional neural network from scratch on the public Cats vs Dogs filtered dataset. The goal is to understand the core building blocks of image classification before using transfer learning.

## What This Lab Demonstrates

- Downloading and extracting a public image dataset
- Image preprocessing and augmentation
- Convolution and max-pooling layers
- Dense classifier layers
- SGD optimizer with momentum
- Validation-based evaluation
- Single-image prediction helper

## Model Architecture

```text
Conv2D -> MaxPooling2D
Conv2D -> MaxPooling2D
Conv2D -> MaxPooling2D
Conv2D -> MaxPooling2D
Flatten
Dense(512, ReLU)
Dense(2, Softmax)
```

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the lab:

```bash
python src/main.py
```

## Dataset

The script downloads the public `cats_and_dogs_filtered.zip` dataset at runtime. Dataset files are not committed to this repository.

## Note

The validation directory from the dataset is used for evaluation in this learning lab.
