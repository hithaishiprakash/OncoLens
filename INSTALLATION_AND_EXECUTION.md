Replace the complete `INSTALLATION_AND_EXECUTION.md` content with this version. The dataset structure now shows only `cancer` and `non_cancer`.

# Installation and Execution Guide

## 1. Prerequisites

Install the following software before running the project:

- Python 3.10 or later
- Git
- Visual Studio Code or another Python code editor
- At least 8 GB RAM
- Internet connection for downloading Python packages and ResNet50 pretrained weights

A GPU is optional but recommended for faster ResNet50 training.

## 2. Clone the Repository

Open PowerShell or Command Prompt and run:

```powershell
git clone https://github.com/hithaishiprakash/OncoLens.git
```

Open the project folder:

```powershell
cd OncoLens
```

## 3. Create a Virtual Environment

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate the environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 4. Install Dependencies

Install all required Python libraries:

```powershell
python -m pip install -r requirements.txt
```

The project requires TensorFlow, OpenCV, NumPy, pandas, Scikit-learn, Matplotlib, Seaborn, and Streamlit.

## 5. Dataset Setup

The dataset is not included in this repository.

Create the following folder structure:

```text
data/
└── raw/
    ├── cancer/
    └── non_cancer/
```

Place cancer images inside `data/raw/cancer/`.

Place non-cancer images inside `data/raw/non_cancer/`.

## 6. Train the ResNet50 Model

Run the following command from the main project folder:

```powershell
python -m src.train --data-dir data/raw --output-dir artifacts_evaluation --epochs 25 --fine-tune-epochs 10 --folds 5
```

After training completes, the following files are generated:

```text
artifacts_evaluation/
├── best_model.keras
├── classes.txt
├── cross_validation_metrics.csv
├── confusion_matrix.png
└── roc_curve.png
```

## 7. Run the Dashboard

Open `app.py` and ensure this line points to the trained model:

```python
model_path = Path("artifacts_evaluation/best_model.keras")
```

Start the Streamlit dashboard:

```powershell
python -m streamlit run app.py
```

Open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## 8. Use the Dashboard

1. Open the dashboard in a web browser.
2. Click the image-upload button.
3. Upload an oral-lesion image.
4. View the cancer/non-cancer prediction.
5. View the Grad-CAM heatmap.
6. Review preprocessing details and uncertainty information.

## 9. Predict One Image from the Terminal

```powershell
python -m src.predict --model artifacts_evaluation/best_model.keras --image "path\to\image.jpg" --class-names cancer non_cancer
```

## 10. Export TensorFlow Lite Model

```powershell
python -m src.export_tflite --model artifacts_evaluation/best_model.keras --output artifacts_evaluation/oncolens_resnet50.tflite
```

## 11. Important Note

OncoLens is an academic research prototype only. It is not clinically validated and must not be used as a replacement for professional medical examination, diagnosis, or treatment advice.