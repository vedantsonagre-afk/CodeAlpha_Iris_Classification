# CodeAlpha Data Science Internship - Task 1
# 🌸 Iris Flower Classification

An end-to-end Machine Learning project to classify Iris flower species into **Setosa**, **Versicolor**, and **Virginica** based on physical measurements using **Scikit-Learn** and a **Decision Tree Classifier**.

---

## 📌 Project Overview

The Iris flower dataset is one of the most famous datasets in machine learning and pattern recognition. The objective of this project is to build an automated machine learning classification model that takes 4 flower measurements (features) and accurately predicts the species of the flower.

### 🌿 Features (Input Data)
1. **Sepal Length (cm)** - Outer petal/leaf length
2. **Sepal Width (cm)** - Outer petal/leaf width
3. **Petal Length (cm)** - Inner petal length
4. **Petal Width (cm)** - Inner petal width

### 🎯 Target Classes (Output Species)
- `Iris-setosa`
- `Iris-versicolor`
- `Iris-virginica`

---

## 📂 Project Directory Structure

```text
CodeAlpha_Iris_Classification/
│
├── .venv/                      # Python virtual environment
├── iris_classification.py      # Main complete Python ML script
├── iris_decision_tree.png      # Saved Decision Tree visualization
├── requirements.txt            # Required Python packages list
└── README.md                   # Project documentation & execution guide
```

---

## 🛠️ Tech Stack & Libraries

- **Language:** Python 3.12+
- **Machine Learning:** `scikit-learn` (Dataset loading, Train-Test split, Decision Tree Classifier, Evaluation metrics)
- **Data Manipulation:** `pandas` (DataFrames and tabular data handling)
- **Data Visualization:** `matplotlib` (Decision tree structure plotting and export)

---

## 🚀 Step-by-Step Installation & Setup

If you are running this project on a new computer or fresh environment, follow these steps in your terminal (PowerShell / Command Prompt):

### Step 1: Clone or Open Project Folder
```powershell
cd c:\Users\vedan\OneDrive\Desktop\CodeAlpha_Iris_Classification
```

### Step 2: Create a Virtual Environment
A virtual environment ensures project dependencies are isolated and do not conflict with system-level packages:
```powershell
python -m venv .venv
```

### Step 3: Activate the Virtual Environment
- **On Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **On Windows (Command Prompt):**
  ```cmd
  .\.venv\Scripts\activate.bat
  ```

### Step 4: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

---

## 🏃 How to Run the Project

Execute the main script using the Python virtual environment:

```powershell
.\.venv\Scripts\python.exe iris_classification.py
```
*(Or simply `python iris_classification.py` if your virtual environment is activated.)*

---

## 📊 Workflow & Methodology (How it Works)

1. **Dataset Loading:**
   The dataset is loaded directly using `sklearn.datasets.load_iris()`. It contains 150 total records (50 samples for each of the 3 species).

2. **Train-Test Split:**
   The data is divided into **80% training data** (120 samples) and **20% testing data** (30 samples). `stratify=y` is applied so that all three classes are represented equally in both subsets.

3. **Model Selection & Training:**
   A **Decision Tree Classifier** (`max_depth=3`) is fitted onto the training data (`X_train`, `y_train`). The tree learns decision rules (e.g., *petal length <= 2.45 cm -> Setosa*).

4. **Evaluation:**
   The trained model predicts the classes for the unseen test data (`X_test`), and the predictions are evaluated against actual labels (`y_test`).

5. **Visualization:**
   The trained decision rules are drawn and automatically saved as a high-resolution diagram `iris_decision_tree.png`.

6. **New Prediction Testing:**
   Sample measurements of unseen flowers are fed to the model to demonstrate real-time classification.

---

## 📈 Results & Evaluation

The script was executed and verified. The model achieved high accuracy on test data:

### 1. Accuracy
- **Overall Accuracy:** **`96.67%`**

### 2. Classification Report
```text
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       1.00      0.90      0.95        10
   virginica       0.91      1.00      0.95        10

    accuracy                           0.97        30
   macro avg       0.97      0.97      0.97        30
weighted avg       0.97      0.97      0.97        30
```

- **Precision:** Out of all flowers predicted as a certain species, how many were correctly identified.
- **Recall:** Out of all actual flowers of a species, how many did the model correctly find.
- **F1-Score:** Harmonic balance between precision and recall.

### 3. Confusion Matrix
```text
[[10  0  0]
 [ 0  9  1]
 [ 0  0 10]]
```
- **Setosa:** 10 out of 10 correctly classified (100%).
- **Versicolor:** 9 out of 10 correctly classified.
- **Virginica:** 10 out of 10 correctly classified (100%).

### 4. Predictions on New Flower Samples
| Sample | Sepal L (cm) | Sepal W (cm) | Petal L (cm) | Petal W (cm) | Predicted Species | Confidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sample A** | 5.1 | 3.5 | 1.4 | 0.2 | **SETOSA** | 100.0% |
| **Sample B** | 6.0 | 2.9 | 4.5 | 1.5 | **VERSICOLOR** | 100.0% |
| **Sample C** | 6.9 | 3.1 | 5.4 | 2.1 | **VIRGINICA** | 100.0% |

---

## 🌳 Decision Tree Visualization
The decision rules generated by the model are saved as **`iris_decision_tree.png`** in the project folder. You can open and view this image to see exactly how the algorithm splits data at each step.

---

## 💡 Key Learnings for Beginners

1. **Features vs Labels:** Features ($X$) are the measurements (inputs); Labels ($y$) are the answers/species (outputs).
2. **Train vs Test:** Never evaluate a model on the same data it learned from, to ensure it generalizes well to unseen real-world data.
3. **Decision Trees:** Simple, interpretable, and mimic human decision-making via simple threshold conditions.

---

## 👨‍💻 Author
- **Intern:** Vedant
- **Internship:** CodeAlpha Data Science Internship
- **Task:** Task 1 - Iris Flower Classification
