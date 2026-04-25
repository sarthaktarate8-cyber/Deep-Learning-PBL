# 💵 Fake Currency Detection System

> **AI-Powered Currency Authentication using Deep Learning & Computer Vision**

A complete Deep Learning project that uses a **Convolutional Neural Network (CNN)** to detect whether an Indian currency note (₹500 / ₹2000) is **REAL** or **FAKE** with high accuracy.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage Guide](#-usage-guide)
- [Model Details](#-model-details)
- [Results](#-results)
- [Screenshots](#-screenshots)
- [Future Scope](#-future-scope)
- [References](#-references)

---

## 🎯 Project Overview

Counterfeit currency detection is a critical challenge for financial institutions and businesses. This project implements an **automated fake currency detection system** using Deep Learning techniques.

### Problem Statement
Manual verification of currency notes is time-consuming and error-prone. This system automates the process using Computer Vision and a trained CNN model.

### Solution
A CNN-based binary classifier that:
1. Accepts an image of a currency note as input
2. Preprocesses the image (resize, normalize, denoise)
3. Classifies the note as **REAL** or **FAKE**
4. Provides confidence percentage and authenticity score

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **CNN Model** | Custom 4-block Convolutional Neural Network |
| 📊 **Data Augmentation** | 12+ augmentation techniques for robust training |
| 🖼️ **Image Preprocessing** | Noise reduction, resizing, normalization |
| 🌐 **Web Interface** | Modern Streamlit UI with glassmorphism design |
| 📈 **Visualization** | Training curves, confusion matrix, probability charts |
| 💾 **Model Persistence** | Saved as `.h5` for easy deployment |
| 🔍 **Detailed Output** | Confidence %, authenticity score, class probabilities |

---

## 🏗️ Architecture

### CNN Model Architecture

```
┌──────────────────────────────────────────┐
│  Input Layer         (128 × 128 × 3)    │
├──────────────────────────────────────────┤
│  Conv2D(32, 3×3) + BatchNorm + MaxPool  │
│  Conv2D(64, 3×3) + BatchNorm + MaxPool  │
│  Conv2D(128, 3×3) + BatchNorm + MaxPool │
│  Conv2D(256, 3×3) + BatchNorm + MaxPool │
├──────────────────────────────────────────┤
│  Flatten                                 │
│  Dense(512) + BatchNorm + Dropout(0.5)  │
│  Dense(256) + BatchNorm + Dropout(0.3)  │
│  Dense(1) + Sigmoid                      │
└──────────────────────────────────────────┘
```

### System Flow

```
Image Input → Preprocessing → CNN Model → Prediction → UI Output
     │              │             │            │            │
  Upload     Resize+Normalize  Forward     Real/Fake   Confidence
  Image      Denoise+Augment    Pass       Classify     Scores
```

---

## 📁 Project Structure

```
DL PBL/
├── Dataset/                        # Raw dataset (your original images)
│   ├── 2000_dataset/              # Real ₹2000 note images
│   ├── 500_dataset/               # Real ₹500 note images
│   ├── Fake Notes/                # Fake note images
│   │   ├── 2000/
│   │   └── 500/
│   ├── 2000_Features/             # Feature-extracted images
│   ├── 500_Features/
│   ├── 2000_Features Dataset/
│   └── 500_Features Dataset/
│
├── dataset/                        # Processed dataset (generated)
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   ├── test/
│   │   ├── real/
│   │   └── fake/
│   └── validation/
│       ├── real/
│       └── fake/
│
├── model/                          # Trained models
│   ├── fake_currency_detector.h5  # Final trained model
│   ├── best_model.h5             # Best validation model
│   └── saved_model/              # TF SavedModel format
│
├── plots/                          # Training visualizations
│   ├── training_history.png       # Accuracy & loss curves
│   ├── confusion_matrix.png       # Confusion matrix heatmap
│   └── classification_report.txt  # Precision, recall, F1
│
├── prepare_dataset.py             # Dataset preparation & augmentation
├── train_model.py                 # CNN model training pipeline
├── predict.py                     # Standalone prediction script
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone / Navigate to Project
```bash
cd "DL PBL"
```

### Step 2: Create Virtual Environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 📖 Usage Guide

### Step 1: Prepare Dataset
Organize raw images into train/test/validation splits with augmentation:
```bash
python prepare_dataset.py
```

**What this does:**
- Collects real & fake images from `Dataset/` folder
- Applies preprocessing (resize to 128×128, noise reduction)
- Performs data augmentation (rotation, flip, zoom, brightness, noise)
- Splits data: 70% train, 15% validation, 15% test
- Saves to `dataset/` folder

### Step 2: Train the CNN Model
```bash
python train_model.py
```

**What this does:**
- Creates data generators with real-time augmentation
- Builds the CNN model (4 conv blocks + 2 dense layers)
- Trains for up to 50 epochs with early stopping
- Saves training plots to `plots/`
- Saves the model to `model/fake_currency_detector.h5`
- Evaluates on test set and prints classification report

### Step 3: Run Prediction (CLI)
```bash
python predict.py path/to/currency_image.jpg
```

**Example Output:**
```
=======================================================
   FAKE CURRENCY DETECTION SYSTEM — PREDICTION
=======================================================
   Image:          test_note.jpg
-------------------------------------------------------
   Prediction:     ✅  REAL NOTE
   Confidence:     97.4%
   Authenticity:   97.0%
-------------------------------------------------------
   P(Real):        0.974
   P(Fake):        0.026
=======================================================
```

### Step 4: Launch Web Application
```bash
streamlit run app.py
```

**Web UI Features:**
- Upload currency note image (drag & drop)
- See original and preprocessed image side by side
- View prediction result with animated confidence meter
- Check probability distribution chart
- View detailed analysis breakdown

---

## 🧠 Model Details

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Input Size | 128 × 128 × 3 (RGB) |
| Batch Size | 16 |
| Epochs | 50 (with early stopping) |
| Learning Rate | 0.0001 (Adam optimizer) |
| Loss Function | Binary Cross-Entropy |
| Dropout Rates | 0.5, 0.3 |

### Data Augmentation Techniques

| Technique | Parameter |
|-----------|-----------|
| Rotation | ±20° |
| Width Shift | ±20% |
| Height Shift | ±20% |
| Shear | 15% |
| Zoom | ±20% |
| Horizontal Flip | Yes |
| Brightness | 80%-120% |
| Gaussian Noise | σ=10 |

### Callbacks

1. **EarlyStopping** — Stops training if validation loss doesn't improve for 10 epochs
2. **ModelCheckpoint** — Saves the best model based on validation accuracy
3. **ReduceLROnPlateau** — Reduces learning rate by 50% if loss plateaus for 5 epochs

---

## 📊 Results

After training, the following outputs are generated:

### Training History
- **Accuracy plot**: Training vs Validation accuracy over epochs
- **Loss plot**: Training vs Validation loss over epochs
- Saved in `plots/training_history.png`

### Evaluation Metrics
- **Confusion Matrix**: Visualized as heatmap (`plots/confusion_matrix.png`)
- **Classification Report**: Precision, Recall, F1-Score for each class

### Expected Output Example
```
Prediction: REAL NOTE
Confidence: 97.4%
Authenticity Score: 97%
P(Real): 0.974
P(Fake): 0.026
```

---

## 🔮 Future Scope

| Enhancement | Description |
|-------------|-------------|
| 🌍 **Multi-Currency Support** | Extend to USD, EUR, GBP and other currencies |
| 📱 **Mobile App** | Deploy as Android/iOS app using TFLite |
| 🔬 **Feature Analysis** | Add UV light simulation and watermark detection |
| 🤖 **Transfer Learning** | Use pretrained models (ResNet, VGG16, EfficientNet) |
| 📹 **Real-time Detection** | Live camera feed for real-time classification |
| ☁️ **Cloud Deployment** | Deploy on AWS/GCP with REST API |
| 🏦 **Bank Integration** | API integration for ATM and bank systems |
| 📊 **Explainable AI** | Add Grad-CAM visualization for model interpretability |
| 🔐 **Security Features** | Microprint detection, serial number analysis |
| 📈 **Ensemble Models** | Combine multiple models for higher accuracy |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|-----------|---------|
| Python 3.x | Programming Language |
| TensorFlow 2.x | Deep Learning Framework |
| Keras | High-level Neural Network API |
| OpenCV | Image Processing |
| NumPy | Numerical Computation |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Plotting |
| Scikit-learn | Evaluation Metrics |
| Streamlit | Web Application Framework |
| Pillow | Image Handling |

---

## 📝 Step-by-Step Explanation

### 1. Data Collection & Preparation
- Raw images of real and fake currency notes are collected
- Images are organized into train/test/validation splits (70/15/15)
- Data augmentation generates additional training samples

### 2. Image Preprocessing
- Images are resized to 128×128 pixels for uniform input
- Gaussian blur is applied for noise reduction
- Pixel values are normalized to [0, 1] range

### 3. CNN Model Building
- Four convolutional blocks progressively extract features
- MaxPooling reduces spatial dimensions
- BatchNormalization stabilizes training
- Dropout prevents overfitting
- Final sigmoid layer outputs real/fake probability

### 4. Model Training
- Adam optimizer with learning rate 0.0001
- Binary cross-entropy loss for binary classification
- Early stopping prevents overfitting
- Best model checkpoint is saved automatically

### 5. Evaluation
- Model is evaluated on unseen test images
- Confusion matrix shows true/false positives and negatives
- Classification report provides precision, recall, and F1-score

### 6. Prediction & Deployment
- Trained model is loaded for inference
- Single image prediction with confidence scores
- Streamlit web app provides user-friendly interface

---

## 📄 License

This project is developed for educational and academic purposes as part of a Deep Learning PBL (Project-Based Learning) assignment.

---

## 👏 Acknowledgements

- TensorFlow & Keras documentation
- OpenCV library for image processing
- Streamlit for rapid web app development

---

*Built with ❤️ using Deep Learning & Computer Vision*
