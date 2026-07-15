# Artificial Intelligence Algorithms and Deep Learning

Implementation of classical machine learning algorithms from scratch together with deep learning models for image classification.

This project combines two different areas of Artificial Intelligence:

- Classical supervised learning by implementing Decision Trees and Random Forests from scratch using NumPy.
- Deep Learning using Convolutional Neural Networks (CNNs) and Transfer Learning with VGG16 for image classification.

## Features

### Decision Trees (from scratch)

- Entropy-based Information Gain splitting
- Recursive tree construction
- Configurable maximum depth
- Minimum samples per node
- Probability prediction
- Tree visualization

### Random Forest (from scratch)

- Bootstrap sampling
- Majority voting
- Multiple decision trees
- Hyperparameter tuning
- Evaluation on several real-world datasets

Datasets include:

- Iris
- Breast Cancer Wisconsin
- Adult Income
- IMDb Reviews
- Congressional Voting Records
- Credit Approval
- Handwritten Digits

### Deep Learning

Three image classification models were developed for the TensorFlow Flowers dataset.

#### CNN Baseline

- Convolutional Neural Network built from scratch
- MaxPooling
- Dense classifier

#### Improved CNN

- Data Augmentation
- Dropout
- Reduced overfitting

#### Transfer Learning

- VGG16 pretrained on ImageNet
- Fine-tuning
- Early Stopping
- Image augmentation

## Technologies

- Python
- NumPy
- TensorFlow
- Keras
- Scikit-learn (preprocessing only)
- Matplotlib

## Repository Structure

```
.
├── trabajo_aia_25_26_parte_I_sc.py
├── trabajo_aia_25_26_parteII.ipynb
├── datasets/
└── README.md
```

## Learning Outcomes

This project demonstrates:

- Implementation of machine learning algorithms without relying on existing libraries.
- Understanding of entropy, information gain and ensemble methods.
- Hyperparameter tuning.
- Convolutional Neural Networks.
- Transfer Learning.
- Image preprocessing and augmentation.
- Model evaluation and performance comparison.

## Author

Álvaro Castro Sanleandro
