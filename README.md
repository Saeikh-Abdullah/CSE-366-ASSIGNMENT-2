# CSE-366 Assignment 2: Image Classification with Model Interpretability

This project implements an image classification application using various deep learning models. Users can upload an image and select from several available models (CNN, VGG16, DenseNet121, EfficientNetB0) for prediction. Additionally, the application provides model interpretability features such as Grad-CAM, Grad-CAM++, Eigen-CAM, Ablation-CAM, and LIME for better understanding of the model's predictions.

## Features

- **Image Classification**: Classify uploaded images using selected models.
- **Model Interpretability**: Visualize and understand the model's predictions using methods like Grad-CAM, Grad-CAM++, Eigen-CAM, Ablation-CAM, and LIME.
- **Customizable**: Change model architecture and explanation methods through the UI.

## Available Models

| Model             | Description                                           | Weights File                          |
|-------------------|-------------------------------------------------------|---------------------------------------|
| **CNN**           | Custom CNN architecture for image classification.     | `cnn_model_weights.h5`                |
| **VGG16**         | 16-layer VGG network for feature extraction and classification. | `vgg16_model_weights.h5`              |
| **DenseNet121**   | 121-layer DenseNet model for image classification.    | `densenet121_model_weights.h5`        |
| **EfficientNetB0**| EfficientNetB0 architecture for efficient image classification. | `efficientnetb0_model_weights.h5`     |

## Environment Setup

Follow these steps to set up the environment:

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Saeikh-Abdullah/CSE-366-ASSIGNMENT-2.git
   cd CSE-366-ASSIGNMENT-2
