# Brain Tumor MRI Image Classification

A deep-learning project that classifies brain MRI images into four categories. It compares a **custom Convolutional Neural Network (CNN)** with three transfer-learning architectures: **MobileNetV2, ResNet50V2, and EfficientNetB0**. The project includes dataset preparation, exploratory data analysis, model training, evaluation, model selection, and a Streamlit web application.

> **Educational project. Not a medical device and not a diagnosis.** The model only reports which class it favours for an image. Only a qualified clinician can interpret a scan. Never use this project to make decisions about a patient's care.

## Problem Statement

Classify brain MRI images into tumor categories using deep learning, compare different CNN architectures, and deploy an interactive application that displays the predicted class and confidence score.

**Project scope:** Educational deep-learning experimentation, model comparison, MRI image classification, and interactive demonstration using Streamlit.

## Objectives

1. Prepare a reliable dataset by checking image quality, duplicates, and potential data leakage.
2. Explore class distribution, image dimensions, brightness, and image quality.
3. Train and compare four deep-learning architectures using consistent dataset splits and random seed settings.
4. Evaluate models using accuracy, macro precision, macro recall, macro F1-score, ROC-AUC, tumor detection recall, inference speed, and model size.
5. Select a deployment model using validation results.
6. Develop a Streamlit application for interactive MRI image classification.

## Dataset

**Dataset:** Brain Tumor MRI Multi-Class Dataset.

**Dataset source:** [Google Drive Dataset](https://drive.google.com/drive/folders/1C9ww4JnZ2sh22I-hbt45OR16o4ljGxju?usp=sharing)

The dataset is not included in this repository. Users must obtain the dataset separately and follow the setup instructions.

### Classes

The dataset contains four categories:

- `glioma`
- `meningioma`
- `no_tumor`
- `pituitary`

### Dataset Distribution

| Class | Train Images | Test Images |
|---|---:|---:|
| Glioma | 507 | 80 |
| Meningioma | 358 | 63 |
| No Tumor | 335 | 49 |
| Pituitary | 438 | 54 |
| **Total** | **1,638** | **246** |

The notebook separates 15% of the training images into a stratified validation set. The resulting split contains:

- Training: 1,392 images
- Validation: 246 images
- Testing: 246 images

The test set is kept separate from model training and model selection.

### Data Leakage Handling

During dataset preparation, 57 glioma training images were identified as augmented copies of scans also present in the test set. These images shared original-scan identifiers in their filenames.

The identified images were moved out of the training dataset using `prepare_dataset.py`. The test set was left unchanged.

Patient-level separation cannot be independently verified without patient identifiers.

## Project Workflow

### 1. Dataset Preparation

- Load and inspect the dataset.
- Identify class distribution.
- Check corrupt images and duplicate files.
- Detect potential train-test leakage.
- Prepare reproducible training, validation, and testing splits.

### 2. Exploratory Data Analysis

The notebook explores:

- Class distribution.
- Image dimensions and aspect ratios.
- Image brightness and intensity.
- Image quality.
- Representative MRI images.
- Dataset characteristics and potential limitations.

### 3. Image Preprocessing

A shared preprocessing module, `preprocessing.py`, is used to maintain consistency between model training, evaluation, and application inference.

Preprocessing includes:

- RGB image conversion.
- Resizing to 224 × 224 pixels.
- Bilinear interpolation.
- Model-specific input scaling.

### 4. Data Augmentation

Training images undergo augmentation techniques such as:

- Horizontal flipping.
- Rotation.
- Zoom.
- Width and height shifting.
- Brightness adjustment.

Augmentation is applied only to training data.

### 5. Model Development

Four architectures are included:

1. Custom CNN
2. MobileNetV2
3. ResNet50V2
4. EfficientNetB0

The transfer-learning architectures were included for comparison. Pretrained-weight downloads encountered network errors during the training run, so successful ImageNet-pretrained initialization should not be assumed.

### 6. Model Training

The training pipeline includes:

- Early stopping.
- Model checkpointing.
- Learning-rate reduction.
- Class weighting when required.
- Training history tracking.
- Model comparison.
- Training resumption support.

### 7. Model Selection

The deployment model is selected using validation metrics rather than test performance.

The selection strategy considers macro F1-score, tumor detection recall, and inference speed.

## Results

The selected deployment model is **Custom CNN**.

### Selected Model Performance

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.8171 | 0.7927 |
| Macro Precision | 0.8237 | 0.7976 |
| Macro Recall | 0.7955 | 0.7902 |
| Macro F1-score | 0.7855 | 0.7725 |
| ROC-AUC | 0.9729 | 0.9661 |
| Tumor Detection Recall | 0.9490 | 0.9391 |

### Training Details

| Parameter | Value |
|---|---|
| Selected Model | Custom CNN |
| Epochs Run | 19 |
| Best Epoch | 14 |
| Batch Size | 16 |
| Input Image Size | 224 × 224 |
| Random Seed | 42 |
| Training Mode | Full Run |

The Custom CNN was selected because its validation macro F1-score was within the specified tolerance of the best validation macro F1-score. Tumor detection recall and inference speed were then considered in model selection.

These results are experimental measurements on the available dataset. They do not establish clinical accuracy or suitability for medical use.

## Streamlit Application

The project includes an interactive web application built with Streamlit.

### Application Features

- Upload brain MRI images.
- Validate uploaded image files.
- Preprocess images using the shared preprocessing pipeline.
- Generate predictions using the selected Custom CNN model.
- Display predicted class and confidence information.
- Provide educational and medical-use disclaimers.

### Supported Classes

- Glioma
- Meningioma
- No Tumor
- Pituitary

## Project Structure

```text
brain-tumor-mri-classification/
│
├── app.py
├── app_logic.py
├── preprocessing.py
├── prepare_dataset.py
├── install_bundle.py
│
├── requirements.txt
├── requirements-train.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── train/
│   └── test/
│
├── models/
│   ├── best_model.keras
│   ├── best_model_info.json
│   ├── bundle_manifest.json
│   ├── class_names.json
│   ├── preprocessing_config.json
│   └── README.md
│
├── notebook/
│   └── Brain_Tumor_MRI_Classification.ipynb
│
├── docs/
│   └── SETUP.md
│
└── tests/
    ├── run_all.py
    ├── test_dependencies.py
    ├── test_stage1_dataset.py
    ├── test_stage2_eda.py
    ├── test_stage3_preprocessing.py
    ├── test_stage4_training_eval.py
    ├── test_stage5_bundle.py
    └── test_stage6_app.py
```

The dataset and intermediate training outputs are excluded from the Git repository.

## Technologies Used

- Python 3.11
- TensorFlow
- Keras
- NumPy
- pandas
- scikit-learn
- SciPy
- Pillow
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook
- pytest

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd brain-tumor-mri-classification
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

For running the application:

```bash
pip install -r requirements.txt
```

For notebook execution and model training:

```bash
pip install -r requirements-train.txt
```

### 4. Prepare the Dataset

Download the dataset from the source link and arrange it according to the instructions in `docs/SETUP.md`.

Run:

```bash
python prepare_dataset.py
```

## Running the Streamlit Application

The trained model bundle is stored in the `models/` directory.

If you need to install or restore the model bundle from notebook outputs, run:

```bash
python install_bundle.py
```

Start the application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Upload a supported MRI image to view the model's prediction.

## Running the Notebook

1. Open `notebook/Brain_Tumor_MRI_Classification.ipynb` in VS Code.
2. Select the project's `.venv` Python kernel.
3. Confirm that the dataset is available.
4. Run the notebook cells in sequence.
5. Review the EDA charts, training history, evaluation metrics, and model comparison.
6. Generate the model bundle for application deployment.

**Note:** Full model training can be computationally expensive on a CPU. A GPU-enabled environment such as Google Colab can be used for faster experimentation.

## Automated Testing

The project includes automated tests for dataset handling, EDA, preprocessing, model training and evaluation, model bundle validation, application logic, and dependency declarations.

Run the complete test suite from the project root:

```powershell
python -X utf8 tests/run_all.py
```

**Latest test result: 241/241 checks passed.**

The tests use synthetic data and fake models for several components. They verify software logic and integration assumptions, not clinical performance.

## Limitations

- The project uses a public dataset of 2D MRI images.
- Generalization to other hospitals, scanners, and imaging protocols has not been established.
- Patient-level separation cannot be verified without patient identifiers.
- The model cannot independently verify whether an uploaded image is a brain MRI.
- Confidence indicates how strongly the model favours a class; it is not the probability that a prediction is clinically correct.
- The model has not been clinically validated.
- The system is not approved for medical use.

## Documentation

See the [Setup Guide](docs/SETUP.md) for detailed environment and dataset instructions.

## Repository Information

**Author:** Reshu  
**Academic Background:** B.Tech – Computer Science and Engineering (Artificial Intelligence and Machine Learning)  
**License:** Not yet assigned.

## Medical Disclaimer

This project is developed exclusively for educational and demonstration purposes. It is not a medical device, has not been clinically validated, and must not be used to diagnose, treat, or make medical decisions about any person. Medical images must always be interpreted by qualified healthcare professionals.