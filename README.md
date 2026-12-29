# Breast Cancer Classification Using Artificial Neural Network (ANN)

## 📌 Project Overview

This project implements an Artificial Neural Network (ANN) to classify breast tumors into two categories: **Malignant (Cancerous)** and **Benign (Non-cancerous)**.

The model is developed using Python, TensorFlow and Keras with the Breast Cancer Wisconsin Diagnostic dataset provided by Scikit-learn.

This project demonstrates data preprocessing, neural network implementation, model training, evaluation and visualization.

**Note:** This is an educational machine learning project and is not intended for medical diagnosis.

## 🎯 Objectives

- Load and explore the Breast Cancer Wisconsin Diagnostic dataset.
- Understand the 30 input features and binary target classes.
- Perform data preprocessing and feature standardization.
- Build an Artificial Neural Network using TensorFlow and Keras.
- Train the model using training data.
- Evaluate model performance using test data.
- Visualize accuracy, loss and classification results.

## 📊 Dataset Information

**Dataset Name:** Breast Cancer Wisconsin Diagnostic Dataset

**Source:** Scikit-learn (`load_breast_cancer()`)

| Description | Details |
|---|---:|
| Total Records | 569 |
| Input Features | 30 |
| Target Classes | 2 |
| Training Records | 455 |
| Testing Records | 114 |
| Training Split | 80% |
| Testing Split | 20% |

### Target Classes

| Label | Class | Meaning |
|---|---|---|
| 0 | Malignant | Cancerous |
| 1 | Benign | Non-cancerous |

### Input Features

The dataset contains measurements of cell nuclei, including:

- Mean Radius
- Mean Texture
- Mean Perimeter
- Mean Area
- Mean Smoothness
- Mean Compactness
- Mean Concavity
- Mean Concave Points
- Mean Symmetry
- Mean Fractal Dimension

It also includes radius error, texture error, perimeter error and worst-case measurements.

## 🛠️ Technologies Used

- Python 3.11
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## 🧠 ANN Architecture

The neural network contains an input layer, two hidden layers and one output layer.

| Layer | Neurons | Activation Function |
|---|---:|---|
| Input Layer | 30 | — |
| Hidden Layer 1 | 16 | ReLU |
| Hidden Layer 2 | 8 | ReLU |
| Output Layer | 1 | Sigmoid |

### Model Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Evaluation Metric | Accuracy |
| Epochs | 30 |
| Batch Size | 16 |
| Validation Split | 20% of training data |

## ⚙️ Project Workflow

1. Import the required Python libraries.
2. Load the Breast Cancer Wisconsin dataset.
3. Explore the dataset and feature names.
4. Check target class distribution and missing values.
5. Split the dataset into training and testing sets.
6. Standardize input features using StandardScaler.
7. Create the ANN model using TensorFlow Keras.
8. Compile and train the neural network.
9. Evaluate the model using test data.
10. Generate predictions for test records.
11. Calculate the confusion matrix and classification report.
12. Visualize training accuracy and loss.

## 📈 Data Visualization

### 1. Class Distribution

This graph displays the distribution of malignant and benign records.

![Class Distribution](01_class_distribution.png)

### 2. Confusion Matrix

The confusion matrix shows the actual and predicted classifications.

![Confusion Matrix](02_confusion_matrix.png)

### 3. ANN Training and Validation Accuracy

This graph compares training accuracy and validation accuracy across 30 epochs.

![ANN Accuracy](03_ann_accuracy.png)

### 4. ANN Training and Validation Loss

This graph displays training loss and validation loss during model training.

![ANN Loss](04_ann_loss.png)

## 📊 Model Performance

The ANN model was trained for 30 epochs and evaluated on 114 testing records.

### Actual Test Results

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **95.61%** |
| Test Loss | 0.0938 |
| Correct Predictions | 109 |
| Incorrect Predictions | 5 |
| Testing Records | 114 |

### Confusion Matrix

```text
[[41  1]
 [ 4 68]]
```

| Actual / Predicted | Malignant | Benign |
|---|---:|---:|
| Malignant | 41 | 1 |
| Benign | 4 | 68 |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Malignant | 0.91 | 0.98 | 0.94 | 42 |
| Benign | 0.99 | 0.94 | 0.96 | 72 |
| Accuracy | — | — | 0.96 | 114 |

### Key Observations

- The model achieved 95.61% test accuracy.
- It correctly classified 109 out of 114 test records.
- Malignant class recall was 0.98.
- Benign class precision was 0.99.
- Training and validation performance were monitored over 30 epochs.

These results represent one experimental train-test split and do not establish clinical diagnostic reliability.



## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Breast-Cancer-Classification-ANN
```

### 3. Install the required libraries

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn seaborn
```

### 4. Run the Python program

```bash
python "breast cancer.py"
```

## 🎓 Learning Outcomes

Through this project, I gained practical knowledge of:

- Artificial Neural Networks and deep learning fundamentals.
- Binary classification using TensorFlow and Keras.
- Dataset exploration and preprocessing.
- Feature standardization using StandardScaler.
- Model training and evaluation.
- Confusion matrix and classification metrics.
- Data visualization using Matplotlib and Seaborn.

## ⚠️ Disclaimer

This project is developed exclusively for educational purposes. It is not a clinically validated medical diagnostic system and must not be used for medical decisions.

## 👩‍💻 Author

Vinothini k

Final-Year B.E. Computer Science and Engineering Student

Interested in Data Analytics, Artificial Intelligence and Machine Learning.

GitHub: [vinothini-eng](https://github.com/vinothini-eng)
