"""
CodeAlpha Data Science Internship - Task: Iris Flower Classification
Author: Vedant
Description:
    Iris flower classification using Scikit-Learn's built-in Iris dataset
    and a Decision Tree Classifier.
"""

import sys
import os
import tempfile

# Windows terminal UTF-8 encoding fix
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Matplotlib cache directory warning fix
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Headless backend (image save karne ke liye)
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():
    print("=" * 60)
    print("      CODEALPHA - IRIS FLOWER CLASSIFICATION PROJECT      ")
    print("=" * 60)

    # ---------------------------------------------------------
    # Step 1: Load the Iris Dataset from scikit-learn
    # ---------------------------------------------------------
    print("\n[Step 1] Loading the Iris dataset from scikit-learn...")
    iris = load_iris()

    # Features (X) aur Target (y)
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    # Data ko tabular format (DataFrame) me convert karte hain
    df = pd.DataFrame(X, columns=feature_names)
    df['species'] = [target_names[i] for i in y]

    print("Dataset Loaded Successfully!")
    print(f"Total Samples: {len(df)}")
    print(f"Features: {list(feature_names)}")
    print(f"Classes/Species: {list(target_names)}")

    print("\n--- First 5 Samples (df.head()) ---")
    print(df.head())

    # ---------------------------------------------------------
    # Step 2: Split data into Training and Testing sets
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("[Step 2] Splitting dataset into Training (80%) and Testing (20%)...")
    
    # 80% data model ko sikhane ke liye, 20% test karne ke liye
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples count: {X_train.shape[0]}")
    print(f"Testing samples count:  {X_test.shape[0]}")

    # ---------------------------------------------------------
    # Step 3: Train the Decision Tree Classification Model
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("[Step 3] Training Decision Tree Classifier...")
    
    model = DecisionTreeClassifier(random_state=42, max_depth=3)
    model.fit(X_train, y_train)
    print("Model Training Completed Successfully! [OK]")

    # ---------------------------------------------------------
    # Step 4: Evaluate the Model on Test Data
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("[Step 4] Evaluating Model Performance on Test Data...")
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    
    print("\n--- Detailed Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("--- Confusion Matrix ---")
    conf_matrix = confusion_matrix(y_test, y_pred)
    print(conf_matrix)

    # ---------------------------------------------------------
    # Step 5: Save Decision Tree Visualization as an Image
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("[Step 5] Saving Decision Tree visualization plot...")
    plt.figure(figsize=(12, 8))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=target_names,
        filled=True,
        rounded=True
    )
    plt.title("Iris Classification - Decision Tree", fontsize=14)
    tree_image_file = "iris_decision_tree.png"
    plt.savefig(tree_image_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Tree diagram saved to disk: '{tree_image_file}'")

    # ---------------------------------------------------------
    # Step 6: Prediction for New Flower Samples
    # ---------------------------------------------------------
    print("\n" + "-" * 60)
    print("[Step 6] Predicting species for New Unseen Flower samples...")

    sample_flowers = [
        {"name": "Sample Flower A", "measurements": [5.1, 3.5, 1.4, 0.2]},
        {"name": "Sample Flower B", "measurements": [6.0, 2.9, 4.5, 1.5]},
        {"name": "Sample Flower C", "measurements": [6.9, 3.1, 5.4, 2.1]},
    ]

    for sample in sample_flowers:
        data = [sample["measurements"]]
        prediction_index = model.predict(data)[0]
        predicted_flower = target_names[prediction_index]
        probabilities = model.predict_proba(data)[0]

        print(f"\n{sample['name']}:")
        print(f"  Sepal Length: {data[0][0]} cm, Sepal Width: {data[0][1]} cm")
        print(f"  Petal Length: {data[0][2]} cm, Petal Width: {data[0][3]} cm")
        print(f"  --> Predicted Species: {predicted_flower.upper()}")
        print(f"  --> Confidence: {probabilities[prediction_index] * 100:.1f}%")

    print("\n" + "=" * 60)
    print("           ALL STEPS COMPLETED SUCCESSFULLY!           ")
    print("=" * 60)


if __name__ == "__main__":
    main()
