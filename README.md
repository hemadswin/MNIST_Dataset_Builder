# MNIST Dataset Builder

A Streamlit-based handwritten digit dataset collection platform that converts user-drawn digits into MNIST-compatible training data for machine learning workflows.

## Features

* User-friendly drawing canvas
* Automatic digit progression (0 → 9)
* MNIST-style 28×28 image generation
* Grayscale preprocessing
* 784-pixel feature extraction
* Sample ID generation
* Timestamp tracking
* Contributor tracking
* Dataset analytics dashboard
* CSV dataset export
* Compatible with TensorFlow, PyTorch, and Scikit-Learn

## Project Structure

```text
MNIST_Dataset_Builder/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/
```

## Installation

### Clone Repository

```bash
git clone <repository-url>
cd mnist-dataset-builder
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Run Application

```bash
streamlit run app.py
```

## Dataset Format

The generated dataset follows the structure:

```csv
sample_id,timestamp,user_name,label,pixel_1,...,pixel_784
```

Example:

```csv
1,2026-06-24 14:05:10,Rahul,7,...
```

## Technology Stack

* Python
* Streamlit
* OpenCV
* NumPy
* Pandas
* Pillow
* streamlit-drawable-canvas

## Future Scope

* CNN Training Pipeline
* Real-Time Digit Prediction
* Data Augmentation
* Cloud Storage
* Multi-User Collection
* Experiment Tracking

## Author

Built as part of an end-to-end Handwritten Digit Recognition ecosystem.
