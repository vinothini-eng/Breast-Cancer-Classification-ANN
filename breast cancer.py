
# =====================================================
# BREAST CANCER CLASSIFICATION USING ANN
# Dataset: Breast Cancer Wisconsin Diagnostic
# =====================================================

# 1. IMPORT LIBRARIES

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# =====================================================
# 2. LOAD DATASET
# =====================================================

data = load_breast_cancer()

X = data.data
y = data.target

print("\n========== DATASET INFORMATION ==========")

print("Input Shape:", X.shape)
print("Output Shape:", y.shape)

print("Total Records:", X.shape[0])
print("Total Features:", X.shape[1])

print("Feature Names:")
print(data.feature_names)

print("Target Names:")
print(data.target_names)

# =====================================================
# 3. DATA EXPLORATION
# =====================================================

df = pd.DataFrame(
    X,
    columns=data.feature_names
)

df["target"] = y

print("\n========== FIRST FIVE RECORDS ==========")

print(df.head())

print("\n========== DATASET SHAPE ==========")

print(df.shape)

print("\n========== TARGET CLASS COUNTS ==========")

print(df["target"].value_counts())

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum().sum())

# Save dataset as CSV

df.to_csv("breast_cancer_dataset.csv", index=False)

print("\nDataset CSV saved successfully!")

# =====================================================
# 4. DATASET VISUALIZATION
# =====================================================

plt.figure(figsize=(7, 5))

sns.countplot(
    x="target",
    data=df
)

plt.title("Breast Cancer Class Distribution")

plt.xlabel("Target (0 = Malignant, 1 = Benign)")

plt.ylabel("Number of Records")

plt.xticks(
    [0, 1],
    ["Malignant", "Benign"]
)

plt.savefig(
    "01_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 5. TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# =====================================================
# 6. FEATURE STANDARDIZATION
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("\nFeature standardization completed!")

# =====================================================
# 7. BUILD ANN MODEL
# =====================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(30,)),

    tf.keras.layers.Dense(
        16,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        8,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )

])

print("\n========== ANN MODEL SUMMARY ==========")

model.summary()

# =====================================================
# 8. COMPILE MODEL
# =====================================================

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]

)

print("\nModel compiled successfully!")

# =====================================================
# 9. TRAIN ANN MODEL
# =====================================================

history = model.fit(

    X_train,

    y_train,

    epochs=30,

    batch_size=16,

    validation_split=0.2,

    verbose=1

)

# =====================================================
# 10. MODEL EVALUATION
# =====================================================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n========== MODEL PERFORMANCE ==========")

print("Test Accuracy:", test_accuracy)

print("Test Accuracy Percentage:",
      test_accuracy * 100, "%")

print("Test Loss:", test_loss)

# =====================================================
# 11. PREDICTIONS
# =====================================================

predictions = model.predict(X_test)

predicted_classes = (
    predictions >= 0.5
).astype(int).flatten()

print("\n========== FIRST 10 PREDICTIONS ==========")

print("Predicted Values:")

print(predicted_classes[:10])

print("Actual Values:")

print(y_test[:10])

# =====================================================
# 12. ACCURACY SCORE
# =====================================================

accuracy = accuracy_score(
    y_test,
    predicted_classes
)

print("\nClassification Accuracy:", accuracy)

# =====================================================
# 13. CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    predicted_classes
)

print("\n========== CONFUSION MATRIX ==========")

print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=["Malignant", "Benign"],

    yticklabels=["Malignant", "Benign"]

)

plt.title("ANN Confusion Matrix")

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.savefig(
    "02_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 14. CLASSIFICATION REPORT
# =====================================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        predicted_classes,
        target_names=data.target_names
    )
)

# =====================================================
# 15. TRAINING AND VALIDATION ACCURACY
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.title("ANN Training Performance")

plt.legend()

plt.grid(True)

plt.savefig(
    "03_ann_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 16. TRAINING AND VALIDATION LOSS
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epochs")

plt.ylabel("Loss")

plt.title("ANN Training and Validation Loss")

plt.legend()

plt.grid(True)

plt.savefig(
    "04_ann_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 17. SAVE TRAINED MODEL
# =====================================================

model.save("breast_cancer_ann_model.keras")

print("\nANN Model Saved Successfully!")

# =====================================================
# 18. FINAL RESULT
# =====================================================

print("\n========================================")

print("BREAST CANCER CLASSIFICATION COMPLETED")

print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

print("Test Loss:", round(test_loss, 4))

print("Dataset Records:", len(df))

print("Total Features:", X.shape[1])

print("========================================")
