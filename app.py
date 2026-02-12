import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from PIL import Image

# Add src to path if needed
import sys
if 'src' not in sys.path:
    sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.models import MentalHealthModel
from src.config import TARGET_CURRENT_DISORDER, TARGET_SOUGHT_TREATMENT
from src.database import DatabaseManager

# Page Config
st.set_page_config(
    page_title="Mental Health Risk Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
VIS_DIR = "outputs/visualizations"
DATA_PATH = "data/cleaned_mental_health.csv"
RAW_DATA_PATH = "mental_health.csv"

# --- Helpers ---
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    # Fallback to processing raw if cleaned not found
    if os.path.exists(RAW_DATA_PATH):
        dp = DataPreprocessor()
        return dp.preprocess_pipeline(RAW_DATA_PATH)
    return None

@st.cache_resource
def load_model_handler():
    return MentalHealthModel()

def load_image(filename):
    path = os.path.join(VIS_DIR, filename)
    if os.path.exists(path):
        return Image.open(path)
    return None

# --- Main App ---

st.sidebar.title("🧠 Mental Health AI")
st.sidebar.markdown("---")

# Navigation with Sections using expanding categories or just headers
st.sidebar.header("📍 Navigation")

pages = {
    "🏠 Home": "Home",
    "📊 Data Analysis": "Data Analysis",
    "🤖 Model Performance": "Model Performance",
    "👥 Worker Profiles": "Worker Profiles",
    "⚡ Live Training": "Live Training",
    "🔮 Predict Your Risk": "Predict Your Risk",
    "🌍 Community Insights": "Community Insights",
    "ℹ️ About": "About"
}

selection = st.sidebar.radio("Go to", list(pages.keys()))
page = pages[selection]

if page == "Home":
    st.title("🧠 Mental Health Risk Prediction")
    st.subheader("🚀 EY Hackathon Challenge")
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### 📋 Project Overview
        This project leverages **Machine Learning** to assess mental health risks in the tech industry. 
        It identifies key risk factors and predicts potential mental health issues to improve workplace well-being.
        
        ### 🎯 Key Objectives
        1.  **Analyze** factors contributing to mental health disorders.
        2.  **Predict** the likelihood of a current mental health disorder.
        3.  **Predict** the likelihood of seeking professional treatment.
        4.  **Profile** worker segments using clustering.
        """)
        
        st.success("👈 **Start by navigating using the sidebar!**")
        
    with col2:
        st.info("""
        **Quick Links:**
        - [View Source](https://github.com/)
        - [Validation Report](#)
        """)

elif page == "Data Analysis":
    st.header("📊 Data Analysis")
    st.caption("Exploratory Data Analysis and Statistical Insights")
    
    df = load_data()
    if df is not None:
        tab1, tab2 = st.tabs(["📄 Dataset Preview", "📈 Visualizations"])
        
        with tab1:
            st.subheader("Cleaned Dataset")
            st.write(f"**Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
            st.dataframe(df.head(), use_container_width=True)
            with st.expander("📊 View Descriptive Statistics"):
                st.write(df.describe())
                
        with tab2:
            st.subheader("Key Visualizations")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### 🔥 Correlation Heatmap")
                img = load_image("correlation_heatmap.png")
                if img: st.image(img, use_container_width=True)
            with col2:
                st.markdown("##### 📉 Index Distributions")
                img = load_image("index_distributions.png")
                if img: st.image(img, use_container_width=True)
    else:
        st.error("❌ Data not found. Please run `main.py` first.")

elif page == "Model Performance":
    st.header("🤖 Model Performance")
    st.caption("Evaluation of Machine Learning Models")
    
    # Helper to load and evaluate saved models
    def get_model_metrics(target_name, model_filename):
        df = load_data()
        if df is None: return None
        
        fe = FeatureEngineer(df)
        X, y, _ = fe.prepare_modeling_features(target_name, top_n=10)
        
        handler = load_model_handler()
        model = handler.load_model(model_filename)
        
        if model:
            # Re-evaluate on test set (same random state ensure consistency)
            X_train, X_test, y_train, y_test = handler.prepare_data(X, y)
            y_pred = model.predict(X_test)
            
            from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
            return {
                'accuracy': accuracy_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred, average='weighted'),
                'cm': confusion_matrix(y_test, y_pred)
            }
        return None

    tab1, tab2 = st.tabs(["🩺 Model 1: Current Disorder", "💊 Model 2: Sought Treatment"])
    
    with tab1:
        metrics = get_model_metrics(TARGET_CURRENT_DISORDER, "model_Current Disorder.joblib")
        if metrics:
            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Avg Accuracy", f"{metrics['accuracy']:.4f}")
            col_m2.metric("F1 Score (Weighted)", f"{metrics['f1']:.4f}")
            col_m3.info("Target: Current Mental Health Disorder")
        else:
            st.warning("Model not found. Run main.py to train models.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Feature Importance")
            st.caption("Top factors influencing the prediction.")
            img = load_image("feature_importance_Current Disorder.png")
            if img: st.image(img, use_container_width=True)
        with col2:
            st.markdown("#### Model Comparison")
            st.caption("Performance across different algorithms.")
            img = load_image("model_comparison_Current Disorder.png")
            if img: st.image(img, use_container_width=True)
            
    with tab2:
        metrics = get_model_metrics(TARGET_SOUGHT_TREATMENT, "model_Sought Treatment.joblib")
        if metrics:
            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Avg Accuracy", f"{metrics['accuracy']:.4f}")
            col_m2.metric("F1 Score (Weighted)", f"{metrics['f1']:.4f}")
            col_m3.info("Target: Sought Professional Treatment")
        else:
            st.warning("Model not found. Run main.py to train models.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Feature Importance")
            st.caption("Top factors influencing the prediction.")
            img = load_image("feature_importance_Sought Treatment.png")
            if img: st.image(img, use_container_width=True)
        with col2:
            st.markdown("#### Model Comparison")
            st.caption("Performance across different algorithms.")
            img = load_image("model_comparison_Sought Treatment.png")
            if img: st.image(img, use_container_width=True)

elif page == "Live Training":
    st.header("⚡ Live Model Training")
    st.markdown("Experiment with hyperparameters and retrain models in **real-time**.")
    
    df = load_data()
    if df is not None:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("⚙️ Configuration")
            target_option = st.selectbox("Select Target", [TARGET_CURRENT_DISORDER, TARGET_SOUGHT_TREATMENT])
            model_type = st.selectbox("Algorithm", ["Random Forest", "Gradient Boosting", "Logistic Regression"])
            
            st.markdown("---")
            st.caption("Hyperparameters")
            test_size = st.slider("Test Split Size", 0.1, 0.5, 0.2, 0.05)
            
            params = {}
            if model_type == "Random Forest":
                n_estimators = st.slider("Number of Trees", 10, 500, 100)
                max_depth = st.slider("Max Depth", 1, 50, 10)
                params = {'n_estimators': n_estimators, 'max_depth': max_depth}
            elif model_type == "Gradient Boosting":
                n_estimators = st.slider("Number of Trees", 10, 500, 100)
                learning_rate = st.slider("Learning Rate", 0.01, 1.0, 0.1)
                params = {'n_estimators': n_estimators, 'learning_rate': learning_rate}
            
            if st.button("🚀 Train Model", type="primary"):
                train_clicked = True
            else:
                train_clicked = False
                
        with col2:
            st.subheader("📈 Results")
            if train_clicked:
                with st.spinner("Training model... this may take a moment"):
                    # Prepare Features
                    fe = FeatureEngineer(df)
                    X, y, features = fe.prepare_modeling_features(target_option, top_n=10)
                    
                    handler = load_model_handler()
                    import src.config
                    src.config.TEST_SIZE = test_size
                    
                    model, results = handler.train_custom_model(model_type, params, X, y)
                    
                    # Metrics Display
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Accuracy", f"{results['accuracy']:.4f}")
                    m1.metric("F1 Score", f"{results['f1_score']:.4f}")
                    m3.metric("Support", len(y))
                    
                    st.markdown("#### Confusion Matrix")
                    st.write(results['confusion_matrix'])
                    st.success("✅ Training successfully completed!")
            else:
                st.info("Adjust settings on the left and click 'Train Model' to see results.")

elif page == "Predict Your Risk":
    st.header("🔮 Predict Your Mental Health Risk")
    st.markdown("Enter your details below to get an **AI-powered assessment** of your mental health risk.")
    
    df = load_data()
    if df is not None:
        fe = FeatureEngineer(df)
        X, y, top_features = fe.prepare_modeling_features(TARGET_CURRENT_DISORDER, top_n=10)
        
        with st.container():
            st.markdown("#### 📝 Information Form")
            with st.form("prediction_form"):
                input_data = {}
                col1, col2 = st.columns(2)
                
                for i, feature in enumerate(top_features):
                    with col1 if i % 2 == 0 else col2:
                        if "Index" in feature or "Score" in feature:
                            input_data[feature] = st.slider(f"{feature}", 0.0, 1.0, 0.5)
                        else:
                             input_data[feature] = st.selectbox(f"{feature}", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
                
                s_col1, s_col2, s_col3 = st.columns([1, 1, 1])
                with s_col2:
                    submitted = st.form_submit_button("🧪 Analyze Risk", type="primary", use_container_width=True)
            
        if submitted:
            input_df = pd.DataFrame([input_data])
            handler = load_model_handler()
            
            with st.spinner("🤖 Analyzing patterns..."):
                model, _ = handler.train_custom_model('Random Forest', {'n_estimators': 100}, X, y)
                
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                scaler.fit(X)
                input_scaled = scaler.transform(input_df)
                
                prediction = model.predict(input_scaled)[0]
                prob = model.predict_proba(input_scaled)[0][1]
                
                # Save to Database
                db = DatabaseManager()
                db.save_prediction(input_data, prediction, prob)
                
                st.markdown("---")
                st.subheader("💡 Assessment Result")
                
                c1, c2 = st.columns([1, 2])
                with c1:
                    if prediction == 1:
                        st.error(f"**High Risk**\n\nProbability: `{prob:.1%}`", icon="⚠️")
                    else:
                        st.success(f"**Low Risk**\n\nProbability: `{prob:.1%}`", icon="✅")
                
                with c2:
                    if prediction == 1:
                        st.write("The model suggests potential indicators of mental health challenges. **Recommendation**: Consider discussing with a professional or using workplace resources.")
                    else:
                        st.write("Your profile indicates a stable mental health state based on the provided factors. Keep maintaining your well-being!")
                
                st.toast("Result saved to anonymous database!", icon="💾")

elif page == "Community Insights":
    st.header("🌍 Community Insights")
    st.markdown("Real-time telemetry from **anonymous user predictions**.")
    
    db = DatabaseManager()
    stats = db.get_stats()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("👥 Total Assessments", stats['total'])
    col2.metric("⚠️ High Risk Rate", f"{stats['high_risk_pct']:.1f}%")
    col3.metric("📊 Avg Risk Prob", f"{stats['avg_prob']:.1f}%")
    
    st.markdown("---")
    
    if stats['total'] > 0:
        st.subheader("📜 Recent Activity Log")
        recent_df = db.get_recent_predictions()
        st.dataframe(recent_df, use_container_width=True)
        
        with st.expander("📂 View Full Jude/Admin Database Log"):
            all_df = db.fetch_all_records()
            st.dataframe(all_df, use_container_width=True)
            st.caption(f"Total Records: {len(all_df)}")
    else:
        st.info("No data yet. Go to 'Predict Your Risk' to contribute!", icon="ℹ️")

elif page == "Worker Profiles":
    st.header("👥 Worker Profiles")
    st.caption("Clustering Analysis of Tech Workers")
    
    tab1, tab2 = st.tabs(["📊 Cluster Distribution", "🧩 Profile Characteristics"])
    
    with tab1:
        st.image(load_image("cluster_distribution.png"), use_container_width=True)
    with tab2:
        st.image(load_image("cluster_profiles.png"), use_container_width=True)
        st.info("Interpret these profiles to understand different segments of the workforce.")

elif page == "About":
    st.header("ℹ️ About")
    st.markdown("""
    ### 🧠 Mental Health Risk Prediction Project
    
    **Developed for:** EY Hackathon
    
    **Tech Stack:**
    -   🐍 Python 3.9+
    -   ⚙️ Scikit-Learn (Machine Learning)
    -   🔴 Streamlit (Web App)
    -   💾 SQLite (Database)
    
    **Authors:** EY Hackathon Team
    """)
