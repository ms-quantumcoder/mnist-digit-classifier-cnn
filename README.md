# MNIST Digit Classifier CNN

## Overview

A handwritten digit recognition system built using a Convolutional Neural Network (CNN) in PyTorch.

The model is trained on the MNIST dataset and can classify handwritten digits from 0–9. It also supports predictions on custom handwritten digit images.

---

## Features

- Handwritten digit classification (0–9)
- CNN-based deep learning model
- Image preprocessing and normalization
- Training and validation pipeline
- Accuracy evaluation
- Custom image prediction support
- Model saving and loading

---

## Tech Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Pillow (PIL)

---

## Dataset

**MNIST Handwritten Digits Dataset**

- 60,000 training images
- 10,000 testing images
- Grayscale images
- Image size: 28 × 28 pixels
- 10 output classes (digits 0–9)

---

## Model Architecture

Input Image (1 × 28 × 28)

→ Convolution Layer + ReLU

→ Max Pooling

→ Convolution Layer + ReLU

→ Max Pooling

→ Fully Connected Layer

→ Output Layer (10 Classes)

---

## Training Configuration

**Loss Function:** CrossEntropyLoss

**Optimizer:** Adam

**Evaluation Metric:** Accuracy

---

## Results

- High accuracy on the MNIST test dataset
- Successfully predicts custom handwritten digit images
- Supports inference on external JPG/PNG digit images

---

## Project Structure

```text
MNIST-Digit-Classifier/
│
├── train.py
├── predict.py
├── model.py
├── digit_model.pth
├── README.md
└── sample_images/
```

---

## Future Improvements

- Streamlit web application
- Real-time digit recognition
- Drawing canvas for user input
- Model deployment

---

## Author

Prajeet

Engineering Physics, IIT Ropar
