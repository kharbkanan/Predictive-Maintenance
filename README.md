# ⚙️ ForgeSense — Predictive Maintenance System

> An end-to-end machine learning application for predicting machine failure risk from operating conditions and providing explainable maintenance insights.

## 📌 Overview

**ForgeSense** is a predictive maintenance system designed to estimate the probability of machine failure before an actual breakdown occurs.

The system takes current machine operating conditions such as air temperature, process temperature, rotational speed, torque, tool wear, and machine type as input. A trained **Random Forest classification model** predicts the probability of failure.

The application also uses **SHAP (SHapley Additive exPlanations)** to explain which operating conditions contributed most to the prediction.

Instead of providing only a binary prediction, ForgeSense converts the predicted probability into a **Low, Medium, or High risk level** and provides a recommended maintenance action.

---

## 🎯 Problem Statement

Unexpected machine failures can lead to:

* Unplanned production downtime
* Increased maintenance costs
* Production delays
* Equipment damage
* Reduced operational efficiency

Traditional maintenance approaches often rely on fixed schedules or waiting for equipment failure.

ForgeSense follows a **predictive maintenance approach**, where machine operating conditions are analyzed to identify potential failure risk in advance.

---

## 💡 Solution

ForgeSense follows this workflow:

```text
Machine Operating Conditions
            ↓
     Data Preprocessing
            ↓
     Feature Engineering
            ↓
      Random Forest Model
            ↓
     Failure Probability
            ↓
      Risk Classification
     ┌──────┼──────┐
    Low   Medium  High
            ↓
     Maintenance Action
            ↓
       SHAP Analysis
            ↓
     Explainable Insights
```

---

## 🚀 Key Features

### 1. Machine Failure Prediction

The system predicts the probability that a machine may experience failure based on its current operating conditions.

### 2. Probability-Based Prediction

Instead of displaying only:

```text
Failure / No Failure
```

the application displays a failure probability such as:

```text
27.45%
```

This provides a more informative risk assessment.

### 3. Risk Classification

The predicted probability is converted into three operational risk levels:

| Failure Probability | Risk Level | Recommended Action                          |
| ------------------- | ---------- | ------------------------------------------- |
| < 15%               | 🟢 Low     | Continue normal monitoring                  |
| 15% – 34.99%        | 🟡 Medium  | Increase monitoring and schedule inspection |
| ≥ 35%               | 🔴 High    | Schedule immediate machine inspection       |

### 4. Explainable AI with SHAP

The application uses SHAP to identify the operating conditions that contributed most to the model's prediction.

The visualization shows:

* 🔴 Factors increasing failure risk
* 🔵 Factors reducing failure risk

This helps make the ML prediction more interpretable.

### 5. Operating Condition Monitoring

The application displays important machine conditions including:

* Rotational Speed
* Torque
* Tool Wear
* Temperature Difference

### 6. Interactive Streamlit Application

The trained ML model is integrated into a user-friendly Streamlit interface where users can enter machine conditions and immediately receive a prediction.

---

## 🧠 Machine Learning Approach

### Model

**Random Forest Classifier**

Random Forest was selected because it:

* Handles nonlinear relationships well
* Works effectively with mixed feature types after preprocessing
* Is relatively robust to noisy data
* Provides probability estimates
* Works well with SHAP-based tree model explanations

### Preprocessing

The preprocessing pipeline handles:

* Numerical feature transformation
* Categorical feature encoding
* Consistent preprocessing between training and prediction

The trained preprocessing pipeline is saved separately and loaded by the application.

---

## 🛠️ Feature Engineering

Two additional features were created from the original operating conditions.

### Temperature Difference

```text
Temperature Difference =
Process Temperature − Air Temperature
```

This represents the difference between the machine's process and surrounding air temperature.

### Torque-Speed Interaction

```text
Torque_Speed =
Torque × Rotational Speed
```

This captures the interaction between mechanical load and rotational speed.

---

## 📊 Input Features

The application uses the following machine attributes:

| Feature                | Description                                    |
| ---------------------- | ---------------------------------------------- |
| Type                   | Machine type/category                          |
| Air Temperature        | Air temperature in Kelvin                      |
| Process Temperature    | Process temperature in Kelvin                  |
| Rotational Speed       | Machine rotational speed in rpm                |
| Torque                 | Machine torque in Nm                           |
| Tool Wear              | Tool wear duration in minutes                  |
| Temperature Difference | Difference between process and air temperature |
| Torque_Speed           | Torque × rotational speed                      |

---

## 🔍 Explainability

ForgeSense uses **SHAP (SHapley Additive exPlanations)** to explain individual predictions.

For every prediction, the application identifies the strongest contributing factors.

For example:

```text
Tool Wear          ███████████  ↑ Risk
Torque             ███████      ↑ Risk
Rotational Speed   █████        ↓ Risk
Temperature Diff. ███          ↓ Risk
```

This allows maintenance teams to understand **why** a machine was classified as high or low risk instead of treating the model as a black box.

---

## 🖥️ Application

The application is built using **Streamlit**.

Main sections include:

* Machine Details
* Prediction Result
* Failure Probability
* Risk Level
* Recommended Action
* SHAP Prediction Factors
* Operating Conditions
* Model Information
* System Information

---

## 🧰 Tech Stack

| Technology    | Purpose                            |
| ------------- | ---------------------------------- |
| Python        | Core programming language          |
| Pandas        | Data manipulation                  |
| NumPy         | Numerical operations               |
| Scikit-learn  | Machine learning and preprocessing |
| Random Forest | Failure prediction model           |
| SHAP          | Model explainability               |
| Joblib        | Model serialization                |
| Matplotlib    | Prediction visualization           |
| Streamlit     | Web application                    |

---

## 📁 Project Structure

```text
Predictive-Maintenance/
│
├── app.py
│
├── predict_maintenance.ipynb
│
├── predictive_maintenance_model.pkl
├── predictive_maintenance_preprocessor.pkl
├── predictive_maintenance_config.pkl
│
├── .gitignore
│
└── README.md
```

### File Description

**`app.py`**

Main Streamlit application containing the prediction interface, risk classification, SHAP visualization, and system information.

**`predict_maintenance.ipynb`**

Jupyter Notebook containing the machine learning workflow and model development process.

**`predictive_maintenance_model.pkl`**

Serialized trained Random Forest model.

**`predictive_maintenance_preprocessor.pkl`**

Serialized preprocessing pipeline used to transform input data before prediction.

**`predictive_maintenance_config.pkl`**

Stores model configuration such as the prediction threshold.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/kharbkanan/Predictive-Maintenance.git
```

Move into the project directory:

```bash
cd Predictive-Maintenance
```

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn shap matplotlib streamlit joblib
```

---

## ▶️ Run the Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🔄 Prediction Workflow

1. User enters the machine's current operating conditions.
2. The application creates a structured input DataFrame.
3. Engineered features are calculated.
4. The saved preprocessing pipeline transforms the input.
5. The trained Random Forest model calculates failure probability.
6. The probability is compared with the configured threshold.
7. The system determines the failure prediction.
8. The probability is converted into a Low, Medium, or High risk level.
9. A recommended maintenance action is displayed.
10. SHAP calculates the most influential factors behind the prediction.

---

## 🏭 Industrial Use Case

A predictive maintenance system can support maintenance teams by identifying machines that may require attention before failure occurs.

For example:

```text
Machine A
Failure Probability: 72.40%
Risk: HIGH

↓
Immediate inspection recommended
```

This gives maintenance personnel an opportunity to inspect the machine before an unexpected breakdown.

Potential business benefits include:

* Reduced unplanned downtime
* Better maintenance planning
* Improved equipment availability
* Earlier identification of abnormal conditions
* More informed maintenance decisions

> The model is intended as a decision-support system and should be combined with actual equipment monitoring and professional maintenance procedures in production environments.

---

## 📈 Future Improvements

Potential future improvements include:

* Real-time sensor data integration
* Time-series based failure prediction
* Model performance monitoring
* Automated maintenance alerts
* Historical machine health tracking
* Integration with IoT sensors
* Cloud deployment
* Model retraining pipeline
* Maintenance history integration
* Advanced anomaly detection

---

## 👨‍💻 Project

**ForgeSense — Predictive Maintenance System**

Built as an end-to-end machine learning project covering:

```text
Data → Preprocessing → Feature Engineering
     → Machine Learning → Explainability
     → Risk Assessment → Streamlit Deployment
```

**Machine Learning:** Random Forest
**Explainability:** SHAP
**Application:** Streamlit
**Language:** Python
