# Project Setup Guide

This guide explains how to set up, train, test, and run the Brain Tumor MRI Classification project locally using VS Code.

## Requirements

- Python 3.11 recommended.
- Python 3.10–3.12, subject to TensorFlow compatibility.
- Visual Studio Code.
- Python and Jupyter extensions for VS Code.
- Internet connection for installing dependencies and downloading the dataset.
- Sufficient disk space for the dataset, model files, and training outputs.

## 1. Clone and Open the Repository

Clone the GitHub repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd brain-tumor-mri-classification
```

Open the project folder in VS Code.

## 2. Create a Virtual Environment

Open the VS Code terminal and run:

```powershell
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Select the `.venv` interpreter in VS Code:

1. Press `Ctrl + Shift + P`.
2. Search for `Python: Select Interpreter`.
3. Select the Python interpreter inside `.venv`.

Install the Python and Jupyter extensions if VS Code requests them.

## 3. Install Dependencies

For running the Streamlit application:

```bash
pip install -r requirements.txt
```

For notebook execution, data analysis, and model training:

```bash
pip install -r requirements-train.txt
```

The training requirements include the dependencies needed for the notebook workflow.

## 4. Download and Prepare the Dataset

The dataset is not included in the GitHub repository because the `data/` directory is excluded through `.gitignore`.

Download the Brain Tumor MRI Multi-Class Dataset from the source linked in the main README.

Arrange the dataset using this structure:

```text
data/
├── train/
│   ├── glioma/
│   ├── meningioma/
│   ├── no_tumor/
│   └── pituitary/
│
└── test/
    ├── glioma/
    ├── meningioma/
    ├── no_tumor/
    └── pituitary/
```

After arranging the images, run:

```powershell
python prepare_dataset.py
```

This script checks the dataset and removes identified training images that share original scan identifiers with test images.

The test dataset is not modified.

## 5. Train the Models

Open:

```text
notebook/Brain_Tumor_MRI_Classification.ipynb
```

Select the `.venv` kernel and execute the notebook cells in order.

### Recommended: Smoke Test

Before starting full training:

1. Set `QUICK_RUN = True` in the notebook configuration.
2. Run all cells.
3. Confirm that the data and training workflow execute successfully.

Smoke-test outputs are saved in `outputs_smoke/`.

### Full Training

For full training:

1. Set `QUICK_RUN = False`.
2. Run the notebook cells.
3. Review the model training histories and evaluation results.

Training outputs, evaluation reports, charts, and model files are saved in `outputs/`.

**CPU users:** Training all four models can take many hours. You can reduce the number of models using `MODELS_TO_TRAIN` or use Google Colab with a GPU.

**Memory limitations:** Reduce the batch size using `BATCH_OVERRIDE = 8` if required.

## 6. Install the Trained Model Bundle

The Streamlit application requires the deployment model and its metadata inside the `models/` directory.

### Option A: Local Training

After completing the notebook, run:

```powershell
python install_bundle.py
```

This installs the selected model and associated JSON metadata from `outputs/models/` into `models/`.

### Option B: Google Colab Training

If training was completed in Google Colab:

1. Download the generated `models_bundle.zip`.
2. Place it in the project directory.
3. Extract the archive into `models/`.

For example, in PowerShell:

```powershell
Expand-Archive -Path ".\models_bundle.zip" -DestinationPath ".\models" -Force
```

Verify that the following files exist:

```text
models/
├── best_model.keras
├── best_model_info.json
├── bundle_manifest.json
├── class_names.json
└── preprocessing_config.json
```

## 7. Run the Streamlit Application

From the project root, activate the virtual environment and execute:

```powershell
streamlit run app.py
```

Streamlit displays a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open the URL in your browser.

Upload a supported MRI image to obtain a predicted class and confidence information.

The application includes an educational disclaimer and must not be used for medical diagnosis or treatment decisions.

## 8. Run Automated Tests

The project includes automated checks for:

- Dataset validation and leakage handling.
- Data cleaning and exploratory analysis.
- Image preprocessing.
- Training and evaluation logic.
- Model bundle integrity.
- Application logic.
- Dependency declarations.

Run the complete test suite from the project root:

```powershell
python -X utf8 tests/run_all.py
```

The tests use synthetic images and fake models for several components. They verify software logic and do not establish real-world or clinical model accuracy.

The project's latest recorded test result is **241/241 checks passed**.

## 9. Troubleshooting

### Model files not found

Verify that the `models/` directory contains:

- `best_model.keras`
- `class_names.json`
- `best_model_info.json`
- `preprocessing_config.json`

If the files are missing, install the model bundle using the instructions in Section 6.

### TensorFlow installation problems

Confirm the active Python version:

```powershell
python --version
```

Python 3.11 is the recommended environment for this project.

Reinstall the declared dependencies if necessary.

### Streamlit command not recognized

Confirm that the virtual environment is activated and install the application requirements:

```powershell
pip install -r requirements.txt
```

### Notebook kernel not found

Select the `.venv` interpreter through VS Code's `Python: Select Interpreter` command and restart the notebook kernel.

### Training is too slow

Full training on a CPU can take many hours. Consider reducing the number of models or using a GPU-enabled environment.

---

## Important Disclaimer

This project is developed exclusively for educational and demonstration purposes. It is not a medical device, has not been clinically validated, and must not be used to diagnose, treat, or make medical decisions about any person. MRI images must always be interpreted by qualified healthcare professionals.