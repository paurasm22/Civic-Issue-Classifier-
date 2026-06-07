# 🏙️ Civic Issue Classification Model

A deep learning model for automated civic issue detection using images. The model classifies public infrastructure issues into seven categories, helping authorities and smart city platforms identify and prioritize urban maintenance problems.

## 🚀 Live Demo

**Hugging Face Space:**
https://huggingface.co/spaces/Pau22/Civic_Issue_Classifier

---

## 📌 Overview

This project uses a fine-tuned MobileNetV2 convolutional neural network to classify images of common civic infrastructure issues. The model is designed to support automated issue identification in smart city and community reporting applications.

### Supported Classes

* 🕳️ Potholes
* 🗑️ Garbage
* 💡 Streetlight Issues
* 🌳 Fallen Trees
* ⚠️ Open Manholes
* 🚰 Leaky Pipes
* 🪑 Broken Benches

---

## 🧠 Model Architecture

The classifier is built using Transfer Learning with MobileNetV2.

### Architecture

* Base Model: MobileNetV2 (ImageNet Pretrained)
* Global Average Pooling
* Batch Normalization
* Dropout (0.5)
* Dense Layer (256 Units, ReLU)
* Dropout (0.3)
* Dense Output Layer (7 Classes, Softmax)

### Input Specifications

| Parameter      | Value              |
| -------------- | ------------------ |
| Input Size     | 224 × 224          |
| Channels       | RGB                |
| Output Classes | 7                  |
| Framework      | TensorFlow / Keras |

---

## 📂 Dataset

The model was trained on a custom dataset containing **2,093 images** collected from publicly available sources and manually curated samples.

### Class Distribution

| Class          | Images |
| -------------- | ------ |
| Garbage        | 445    |
| Fallen Trees   | 412    |
| Potholes       | 329    |
| Open Manhole   | 277    |
| Streetlight    | 263    |
| Broken Benches | 195    |
| Leaky Pipes    | 172    |

Total Images: **2,093**

The dataset includes real-world variations in:

* Lighting conditions
* Viewing angles
* Weather conditions
* Urban environments

---

## 📈 Model Performance

### Validation Results

| Metric              | Score |
| ------------------- | ----- |
| Validation Accuracy | 89%   |
| Macro F1 Score      | 0.87  |
| Weighted F1 Score   | 0.88  |

### Per-Class Performance

| Class          | Precision | Recall | F1 Score |
| -------------- | --------- | ------ | -------- |
| Broken Benches | 0.87      | 0.79   | 0.83     |
| Fallen Trees   | 0.93      | 0.84   | 0.88     |
| Garbage        | 0.94      | 0.94   | 0.94     |
| Leaky Pipes    | 0.92      | 0.65   | 0.76     |
| Open Manhole   | 0.86      | 0.87   | 0.86     |
| Potholes       | 0.82      | 0.95   | 0.88     |
| Streetlight    | 0.85      | 1.00   | 0.92     |



## ⚙️ Training Configuration

| Parameter              | Value       |
| ---------------------- | ----------- |
| Model                  | MobileNetV2 |
| Optimizer              | Adam        |
| Batch Size             | 16          |
| Train/Validation Split | 80/20       |
| Transfer Learning      | Yes         |
| Fine Tuning            | Yes         |
| Image Size             | 224 × 224   |

### Data Augmentation

* Rotation
* Horizontal Flip
* Width Shift
* Height Shift
* Brightness Adjustment

---

## 🛠️ Technology Stack

* TensorFlow
* Keras
* MobileNetV2
* NumPy
* PIL
* Gradio
* Hugging Face Spaces

---

## 🎯 Applications

* Smart City Infrastructure Monitoring
* Civic Complaint Classification
* Urban Maintenance Automation
* Municipality Reporting Systems
* Community Issue Detection Platforms

---

## 👨‍💻 Author

**Pauras More**
Information Technology Engineering
SIES Graduate School of Technology

---

## 📄 Research Basis

This model was developed as part of the *Community Issue Reporting and Prioritization Portal* research project and serves as the image classification component of the larger system.

---

## ⭐ Future Improvements

* Additional civic issue categories
* Larger balanced dataset
* Real-time mobile deployment
* Improved performance on leaky pipe detection
* Object detection and localization support
