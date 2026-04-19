# 🤖 TrashSortAI — AI-Powered Waste Classification System

An intelligent waste classification system powered by **neural networks** and **transfer learning**. TrashSortAI uses your device's camera to identify and sort waste into **4 categories** and **11 subcategories**, building a sorted dataset separate from the training data.

---

## ✨ Features

- **🧠 Neural Network Classification** — MobileNetV2-based deep learning model trained on 30,000+ images
- **📷 Real-Time Camera** — Capture waste images directly from your device
- **🎯 High Accuracy** — Transfer learning with two-phase fine-tuning
- **📁 Separate Dataset** — Sorted images saved independently from training data
- **📊 Live Dashboard** — Real-time statistics with interactive charts
- **🖼️ Gallery View** — Browse and manage your sorted dataset
- **💡 Human-in-the-Loop** — Correct misclassifications before saving
- **⌨️ Keyboard Shortcuts** — Space (capture), S (save), F (flip camera), R (retake)
- **📱 Responsive Design** — Works on desktop and mobile

## 🗂️ Waste Categories

| Category | Subcategories | Color |
|---|---|---|
| ☣️ **Hazardous** | Batteries, Chemical-Waste, Medical-Waste | 🔴 Red |
| 🚫 **Non-Recyclable** | Plastic-Wrappers, Styrofoam, Food-Cups | 🟠 Amber |
| 🌿 **Organic** | Food-Waste, Green-Waste | 🟢 Green |
| ♻️ **Recyclable** | Paper, Glass, Plastic-Bottles | 🔵 Blue |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.9+** — [Download Python](https://www.python.org/downloads/)
- **pip** — Comes with Python

### 1. Install Dependencies

```bash
cd TrashSortAI
pip install -r requirements.txt
```

### 2. Download the Dataset

1. Go to [Kaggle Waste Classification Dataset](https://www.kaggle.com/datasets/phenomsg/waste-classification)
2. Download and extract the dataset
3. Place the category folders inside `data/training_data/`:

```
data/training_data/
├── Hazardous/
│   ├── Batteries/
│   ├── Chemical-Waste/
│   └── Medical-Waste/
├── Non-Recyclable/
│   ├── Plastic-Wrappers/
│   ├── Styrofoam/
│   └── Food-Cups/
├── Organic/
│   ├── Food-Waste/
│   └── Green-Waste/
└── Recyclable/
    ├── Paper/
    ├── Glass/
    └── Plastic-Bottles/
```

### 3. Train the Model

```bash
python train.py
```

Training uses **two phases**:
1. **Phase 1**: Train classification head with frozen MobileNetV2 base
2. **Phase 2**: Fine-tune top layers with lower learning rate

The trained model is saved to `models/waste_classifier.keras`.

> ⚡ **GPU Acceleration**: Training is much faster with a CUDA-capable GPU. Without one, expect 30-60 minutes on CPU.

### 4. Run the Application

```bash
python app.py
```

Open your browser at **http://localhost:5000**

---

## 📐 Architecture

```
TrashSortAI/
├── app.py                  # Flask web application
├── train.py                # Model training script
├── config.py               # Centralized configuration
├── requirements.txt        # Python dependencies
│
├── src/                    # Core modules
│   ├── inference.py        # Model loading & prediction
│   ├── preprocessing.py    # Image preprocessing pipeline
│   └── dataset_manager.py  # Sorted dataset management
│
├── static/                 # Frontend assets
│   ├── css/styles.css      # Premium dark theme
│   └── js/                 # Modular JavaScript
│       ├── app.js          # Main controller
│       ├── camera.js       # WebRTC camera handling
│       ├── classifier.js   # API communication
│       └── dashboard.js    # Charts & statistics
│
├── templates/
│   └── index.html          # Single-page application
│
├── data/
│   ├── training_data/      # Kaggle dataset (YOU download)
│   └── sorted_output/      # AI-sorted images (auto-created)
│
├── models/                 # Trained model files
└── tests/                  # Unit tests
```

### Key Design Principles

| Principle | Implementation |
|---|---|
| **Separation of Concerns** | Frontend, Backend, and ML Pipeline are fully decoupled |
| **Single Responsibility** | Each module handles exactly one task |
| **DRY** | Shared preprocessing between training and inference |
| **Error Handling** | Graceful fallbacks if camera or model unavailable |
| **Accessibility** | ARIA labels, keyboard navigation, high contrast |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📡 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serve web interface |
| `/api/classify` | POST | Classify an image (base64) |
| `/api/save` | POST | Save image to sorted dataset |
| `/api/history` | GET | Get classification history |
| `/api/stats` | GET | Get dataset statistics |
| `/api/gallery/<category>` | GET | Get gallery for category |
| `/api/model/status` | GET | Get model status |
| `/api/categories` | GET | Get category definitions |
| `/api/delete` | POST | Delete sorted item |

---

## 🎨 HCI Principles

- **Visibility of System Status** — Loading spinners, confidence meters, model status badge
- **User Control & Freedom** — Correct misclassifications, undo saves, retake photos
- **Error Prevention** — Confidence threshold warnings, confirmation prompts
- **Recognition over Recall** — Color-coded categories with icons
- **Aesthetic & Minimalist Design** — Dark glassmorphism theme, progressive disclosure
- **Accessibility** — WCAG-compliant contrast, ARIA labels, keyboard support

---

## 📄 License

This project is for educational purposes. The dataset is available under the [MIT License](https://www.mit.edu/~amini/LICENSE.md).
