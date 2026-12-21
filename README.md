# OncoLens

OncoLens is an academic AI research prototype for oral lesion image classification using ResNet50 transfer learning.

Features:
- ResNet50 cancer/non-cancer classification
- Adaptive image preprocessing
- Grad-CAM visual explanations
- Monte Carlo Dropout uncertainty estimation
- 5-fold cross-validation
- Confusion matrix and ROC curve evaluation
- Streamlit dashboard

Install:
python -m pip install -r requirements.txt
Train:
python -m src.train --data-dir data/raw --output-dir artifacts_evaluation --epochs 25 --fine-tune-epochs 10 --folds 5

Run dashboard:
python -m streamlit run app.py

Disclaimer:
This is an academic research prototype. It is not clinically validated and must not be used for medical diagnosis.