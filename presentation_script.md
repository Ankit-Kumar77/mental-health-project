# 🎓 Hackathon Presentation Script & Technical Guide

**Project:** Mental Health Risk Prediction in Tech  
**Goal:** Assess and predict mental health risks using Machine Learning.

---

## 🎤 1. The Pitch (30 Seconds)
"Hello judges! We address the critical issue of **mental health in the tech workplace**. 
Existing solutions often lack data-driven personalization. 
Our solution is an AI-powered platform that analyzed over [1000+] records to identify key risk factors. 
We built an interactive **Streamlit Dashboard** that allows users to assess their risk in real-time using a **Random Forest** model, while providing employers with anonymous community insights to foster better workplace environments. 
It's not just analysis; it's a tool for action."

---

## 🏛️ 2. Project Architecture & Live Training Flow

**System Flow with Live Switching:**

```mermaid
graph TD
    User((User/Judge)) -->|Opens App| Web[Streamlit Dashboard]
    
    subgraph "Frontend Layer"
    Web -->|Input Data| Form[Prediction Interface]
    Web -->|View Stats| Viz[Community Insights]
    
    %% Live Training Loop
    User -->|Select Algorithm| Config{Algorithm Selector}
    Config -->|Random Forest| TrainRF[Train RF Model]
    Config -->|Gradient Boosting| TrainGB[Train GBM Model]
    Config -->|Logistic Reg| TrainLR[Train LR Model]
    end
    
    subgraph "Processing Layer"
    Form -->|Raw Input| Pre[Data Preprocessor]
    Pre -->|Scaled Vector| Model[[Active Model]]
    
    TrainRF -->|Update| Model
    TrainGB -->|Update| Model
    TrainLR -->|Update| Model
    end
    
    subgraph "Data Layer"
    Model -->|Save Prediction| DB[(SQLite Database)]
    DB -->|Read Aggregates| Viz
    end
```

**Detailed Explanation of "Live Training":**
1.  **Algorithm Selection**: On the "Live Training" page, we use a `st.selectbox` which lets you choose between:
    -   **Random Forest**: (Best for complex patterns)
    -   **Gradient Boosting**: (Best for high accuracy)
    -   **Logistic Regression**: (Best for interpretability)
2.  **Hyperparameter Tuning**: You can also slide the `Test Size` or `Number of Trees`.
3.  **Real-Time Execution**: When you click "Train Model", the app calls `MentalHealthModel.train_custom_model()`.
    -   This **instantly retrains** the chosen mathematical model on the preprocessing pipeline in memory.
    -   It then outputs the new **Accuracy** and **Confusion Matrix** immediately, allowing us to compare which algorithm works best for this specific dataset.

---

## 📂 3. Codebase Deep Dive (File by File)

### `src/config.py`
-   **What it does**: The central control room.
-   **Key Logic**: Stores file paths, target variable names, and model hyperparameters (like `TEST_SIZE = 0.2`).
-   **Why separate it?**: To avoid "magic numbers" scatter throughout the code. Changing a setting here updates the whole app.

### `src/data_preprocessing.py`
-   **What it does**: Cleans the raw dirty data.
-   **Key Logic**:
    -   `preprocess_pipeline()`: The main tailored function.
    -   *Handling Nulls*: We use **Median Imputation** for scores because it's robust to outliers.
    -   *Encoding*: Converts text answers ("Yes", "No") into numbers (1, 0) so the AI can understand them.

### `src/feature_engineering.py`
-   **What it does**: Creates smarter variables to improve model accuracy.
-   **Key Logic**:
    -   **Composite Indexes**: We combined multiple related questions into single scores (e.g., `workplace_stigma_score`).
    -   **Why?**: Single questions can be noisy. An average of 5 questions about stigma gives a much stronger signal of the true workplace culture.
    -   `get_top_correlations()`: Automatically selects the most important features for training.

### `src/models.py`
-   **What it does**: The Brain. Trains and validates the AI.
-   **Algorithms Used**:
    1.  **Random Forest**: Chosen for its ability to handle complex interactions and resistance to overfitting.
    2.  **Gradient Boosting**: Used for comparison to potentially get higher accuracy.
-   **Evaluation**: We use **F1-Score** (not just accuracy) because mental health cases might be rare (imbalanced classes). F1 ensures we don't just guess "Healthy" for everyone.

### `app.py`
-   **What it does**: The Frontend.
-   **Tech**: Built with **Streamlit** (Python-native web framework).
-   **Features**:
    -   **Live Training**: Allows you to adjust hyperparameters (like "Number of Trees") and see how it affects accuracy immediately.
    -   **Predict Mode**: Takes user input, scales it using `StandardScaler`, and runs it through the saved model.
    -   **Community Insights**: Connects to `src/database.py`.

### `src/database.py` (The Memory)
-   **Why SQLite?**:
    -   We chose **SQLite** because it is *serverless* and *zero-configuration*.
    -   It lives as a single file (`predictions.db`) right in our project, making the app **portable** and **easy to deploy** for this hackathon.
    -   Despite its simplicity, it supports standard SQL, allowing us to average probabilities and count risk levels efficiently.

-   **Real-Time Data Flow**:
    1.  **Capture**: When you click "Analyze Risk", `app.py` captures the 14+ input fields into a JSON-like dictionary.
    2.  **Store**: `DatabaseManager.save_prediction()` opens a connection, inserts a new row with the current `TIMESTAMP`, and commits the transaction immediately.
    3.  **Reflect**: Streamlit's reactive model detects the action. When you switch to "Community Insights", the app re-runs the `SELECT` query.
    4.  **Visualize**: The new row is instantly included in the "High Risk Percentage" calculation, dynamically updating the metrics on the dashboard without a page reload.

---

## 🙋‍♀️ 4. Technical Q&A Cheat Sheet

**Q: Why did you choose Random Forest?**
**A:** It handles categorical data well, provides **feature importance** (so we know *why* it predicts high risk), and is less prone to overfitting than a single Decision Tree.

**Q: How do you handle privacy?**
**A:** The "Community Insights" only shows **aggregated** data or anonymous logs. No names or PII (Personally Identifiable Information) are collected in the prediction form.

**Q: What is the most important predictor found?**
**A:** Our model found that **[Check Model Performance Page]** (likely "Family History" or "Care Options") is the strongest predictor. This validates that biological interactions and workplace support systems are crucial.

**Q: How scalable is this?**
**A:** Currently it runs locally. To scale, we would deploy the Streamlit app to a cloud container (Docker) and switch SQLite to PostgreSQL for concurrent user handling.

---

## 🚀 5. How to Demo
1.  Start on the **Home** page.
2.  Go to **Data Analysis** -> Show the "Correlation Heatmap" (Visual Appeal).
3.  Go to **Live Training** -> Change a slider -> Click Train (Show interactivity).
4.  Go to **Predict Your Risk** -> Enter values -> Submit (Show the AI working).
5.  Go to **Community Insights** -> Show the new entry appearing in the log (Show the Database working).
