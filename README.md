# 🧠 Mental Health Risk Prediction in Tech

**An AI-powered solution to assess and visualize mental health risks in the workplace.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange)

## 🚀 Live Demo
**Try the app here:** [https://ankit-kumar77-mental-health-project-app-tfohc0.streamlit.app/](https://ankit-kumar77-mental-health-project-app-tfohc0.streamlit.app/)

## 🚀 Project Overview

Developed for the **EY Hackathon**, this project analyzes mental health survey data from the tech industry. It goes beyond simple analysis by offering a **predictive engine** that can assess an individual's risk of a mental health disorder and their likelihood of seeking treatment.

We aim to break the stigma by providing data-driven insights and a private, accessible self-assessment tool.

---

## ✨ Key Features

-   **📊 Interactive Dashboard**: A full web application built with Streamlit.
-   **🔮 Real-time Prediction**: Users can assess their risk level instantly using our trained Machine Learning models.
-   **⚡ Live Model Training**: Experiment with hyperparameters (Random Forest, Gradient Boosting) and retrain models on the fly.
-   **🌍 Community Insights**: A dynamic database tracks anonymous statistics from all assessments to show broader trends.
-   **🧠 Advanced ML Pipeline**: Includes automated data cleaning, median imputation, composite feature engineering, and clustering for worker profiling.

---

## 🏛️ System Architecture

```mermaid
graph TD
    A[User/Judge] -->|Opens App| B(Streamlit Web Dashboard)
    B -->|User Input| E(Prediction Form)
    E -->|Features| F[Preprocessing & Scaling]
    F -->|Vector| G[[Random Forest Model]]
    G -->|Probability| B
    
    B -->|Read Stats| D[(SQLite Database)]
    G -->|Save Result| D
    
    H[Raw Survey Data] -->|Offline Training| I[main.py Pipeline]
    I -->|Save Model| G
```

---

## 📂 Project Structure

```text
mental_health_project/
├── data/                         # Raw and processed datasets
├── src/                          # Source code modules
│   ├── config.py                 # Configuration settings
│   ├── data_preprocessing.py     # Cleaning and imputation logic
│   ├── feature_engineering.py    # Composite indexes & feature selection
│   ├── models.py                 # ML training & evaluation (Random Forest/GBM)
│   ├── database.py               # SQLite database manager
│   ├── clustering.py             # K-Means clustering logic
│   └── visualization.py          # Plot generation (Seaborn/Matplotlib)
├── outputs/                      # Generated results
│   ├── models/                   # Saved .joblib models
│   ├── visualizations/           # KPIs and charts
│   └── submission_results.xlsx   # Final Excel report
├── app.py                        # Streamlit Web Application
├── main.py                       # Batch analysis pipeline
├── view_db.py                    # Database inspection utility
└── presentation_script.md        # Guide for Hackathon Q&A
```

---

## 🛠️ Installation & Usage

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Dashboard (Recommended)
This launches the interactive application in your browser:
```bash
streamlit run app.py
```

### 4. Run Batch Analysis
To re-process the data and generate the Excel report and static plots:
```bash
python main.py
```

### 5. Inspect Database
To view the raw SQL data of stored predictions:
```bash
python view_db.py
```

---

## 🧪 Methodology

1.  **Data Preprocessing**: We handle missing values using median imputation and encode categorical variables (Gender, Family History) for ML compatibility.
2.  **Feature Engineering**: We created composite scores (e.g., `Workplace Stigma Score`) by aggregating multiple related survey questions to reduce noise.
3.  **Modeling**: We trained **Random Forest** and **Gradient Boosting** classifiers. We optimized for **F1-Score** to handle the class imbalance effectively.
4.  **Clustering**: We used K-Means to identify distinct "Worker Profiles" based on their mental health attitudes and demographics.

---

## 👥 Authors
**Ankit Kumar**
