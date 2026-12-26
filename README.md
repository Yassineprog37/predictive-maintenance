# ⚙️ Predictive Maintenance – Industrial Machine Failure Prediction

An end-to-end Machine Learning project designed to estimate the risk of industrial machine failure using operating parameters.

## 📌 Project Overview

Unexpected machine failures can cause production downtime, financial losses, and maintenance issues.

This project uses Machine Learning to analyze machine operating conditions and estimate the probability of failure before it occurs.

The application provides an interactive dashboard built with Streamlit, allowing users to simulate machine conditions and visualize failure risk.

## 🎯 Objectives

- Explore and analyze industrial machine data.
- Identify patterns associated with machine failures.
- Train a Machine Learning classification model.
- Evaluate model performance and adjust the decision threshold.
- Deploy an interactive prediction application.

## 📊 Dataset

**AI4I 2020 Predictive Maintenance Dataset**

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

- 10,000 observations
- 14 original features
- Synthetic industrial predictive maintenance data
- Target variable: `Machine failure`

## 🧠 Machine Learning

**Algorithm:** Random Forest Classifier

The model uses the following input features:

- Machine type
- Air temperature (K)
- Process temperature (K)
- Rotational speed (rpm)
- Torque (Nm)
- Tool wear (min)

A decision threshold of **20%** is used in the application to favor the detection of potential failures.

## 🖥️ Application Features

- Interactive machine parameter inputs.
- Estimated failure probability.
- Risk classification (Low / High).
- Machine health assessment.
- Prediction history.
- CSV export of prediction records.
- Data visualization and feature importance.

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib / Plotly

## 🚀 Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Yassineprog37/predictive-maintenance.git
cd predictive-maintenance
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows (Git Bash):

```bash
source .venv/Scripts/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📁 Project Structure

```text
predictive-maintenance/
│
├── app.py
├── predictive_maintenance_model.pkl
├── requirements.txt
├── predictions.db
└── README.md
```

## ⚠️ Disclaimer

This project is an educational Machine Learning application based on a synthetic dataset. Predictions are estimates and should not be used as the sole basis for real industrial maintenance decisions.

## 👨‍💻 Author

**Yassine Wakrim**

Master's student in Data Science and Industrial Systems Analysis (S3AD).

Interested in Machine Learning, Artificial Intelligence, and Industrial Data Analytics.

[GitHub Profile](https://github.com/Yassineprog37)