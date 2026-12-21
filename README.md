# OncoLens
## Project Description

OncoLens is an academic artificial intelligence research project developed to support the analysis of oral-lesion images through deep learning, image processing, explainability, and uncertainty estimation. The system aims to classify oral images into two categories: cancer and non-cancer. It is designed as a decision-support prototype that demonstrates how computer vision can assist in the preliminary analysis of oral lesions.

The project uses a pretrained ResNet50 convolutional neural network with transfer learning. ResNet50 is selected because of its ability to learn meaningful visual features from medical-image datasets while reducing the training effort required for a limited dataset. The pretrained model is initially used as a feature extractor, after which selected layers are fine-tuned to improve adaptation to oral-lesion image classification.

Before model training and prediction, OncoLens applies adaptive image preprocessing. The image quality is assessed using characteristics such as brightness, contrast, sharpness, and noise. Based on these characteristics, the system applies a suitable enhancement technique, including CLAHE, histogram equalization, Gaussian blur or denoising, sharpening, and resizing. This helps improve input-image quality and provides more consistent images to the classification model.

OncoLens also incorporates Explainable Artificial Intelligence using Grad-CAM. Grad-CAM generates visual heatmaps that highlight the areas of an oral image that most influenced the model’s prediction. These heatmaps improve transparency by helping users understand which image regions the ResNet50 model considered important during classification.

To avoid treating every prediction as equally reliable, the project uses Monte Carlo Dropout for uncertainty estimation. The system performs repeated predictions while Dropout remains active and calculates the variation in results. A higher variation indicates higher uncertainty, allowing uncertain cases to be flagged for further specialist review.

The project evaluates model performance using standard metrics such as accuracy, precision, recall, weighted F1-score, ROC-AUC, confusion matrix, and ROC curve. The trained model is also converted into TensorFlow Lite format to support model-size reduction and inference-speed benchmarking.

A Streamlit-based web dashboard is included for demonstration. Users can upload an oral-lesion image and view the predicted class, Grad-CAM heatmap, class probabilities, preprocessing details, and uncertainty information. The dashboard demonstrates the complete working flow of the OncoLens system from image upload to interpretable prediction output.

OncoLens is intended only as an academic research prototype. It is not clinically validated and must not be used as a replacement for examination, diagnosis, or treatment advice from qualified medical professionals.