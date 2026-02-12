"""
Mental Health Risk Prediction Project - Main Script
EY Hackathon Challenge

This script orchestrates the complete analysis pipeline:
1. Data preprocessing and cleaning
2. Feature engineering (3 indexes with correlations)
3. ML model training (2 models)
4. Clustering (worker profiling)
5. Visualization generation
6. Excel output for submission

Usage:
    python main.py
    
Or from Python:
    from main import run_full_analysis
    results = run_full_analysis("path/to/mental_health.csv")
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from typing import Dict, Any

from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.models import MentalHealthModel
from src.clustering import WorkerProfileClustering
from src.visualization import Visualizer
from src.excel_output import ExcelOutputGenerator
from src.config import (
    TARGET_CURRENT_DISORDER, TARGET_SOUGHT_TREATMENT,
    OUTPUT_DIR, DATA_DIR
)


def run_full_analysis(data_path: str, generate_visualizations: bool = True) -> Dict[str, Any]:
    """
    Run the complete mental health risk prediction analysis
    
    Args:
        data_path: Path to the mental_health.csv file
        generate_visualizations: Whether to generate visualization plots
        
    Returns:
        Dictionary with all results
    """
    print("\n" + "="*70)
    print("="*70)
    print("   MENTAL HEALTH RISK PREDICTION - EY HACKATHON CHALLENGE")
    print("="*70)
    print("="*70)
    
    results = {}
    
    # =========================================================================
    # STEP 1: DATA PREPROCESSING
    # =========================================================================
    print("\n\n" + "#"*70)
    print("# PHASE 1: DATA PREPROCESSING")
    print("#"*70)
    
    preprocessor = DataPreprocessor()
    df = preprocessor.preprocess_pipeline(data_path, missing_strategy='median')
    
    # Save cleaned data
    os.makedirs(DATA_DIR, exist_ok=True)
    cleaned_data_path = os.path.join(DATA_DIR, 'cleaned_mental_health.csv')
    preprocessor.save_cleaned_data(cleaned_data_path)
    
    results['preprocessing'] = {
        'original_shape': preprocessor.df.shape if preprocessor.df is not None else None,
        'cleaned_shape': df.shape,
        'cleaned_data_path': cleaned_data_path
    }
    
    # =========================================================================
    # STEP 2: FEATURE ENGINEERING
    # =========================================================================
    print("\n\n" + "#"*70)
    print("# PHASE 2: FEATURE ENGINEERING")
    print("#"*70)
    
    feature_engineer = FeatureEngineer(df)
    
    # Create all composite indexes
    index_df = feature_engineer.create_all_indexes()
    
    # Get correlation summaries
    feature_correlations = feature_engineer.get_feature_correlations_summary()
    
    results['feature_engineering'] = {
        'indexes': index_df,
        'correlations': feature_correlations
    }
    
    # =========================================================================
    # STEP 3: ML MODELING
    # =========================================================================
    print("\n\n" + "#"*70)
    print("# PHASE 3: MACHINE LEARNING MODELING")
    print("#"*70)
    
    model_handler = MentalHealthModel()
    
    # Model 1: Current Mental Health Disorder
    print("\n--- MODEL 1: Current Mental Health Disorder ---")
    X1, y1, features1 = feature_engineer.prepare_modeling_features(
        TARGET_CURRENT_DISORDER, top_n=10
    )
    model1_results = model_handler.train_model_1(X1, y1)
    
    # Save Model 1
    if model1_results.get('best_model') and model_handler.models.get(TARGET_CURRENT_DISORDER):
        best_model_1 = model_handler.models[TARGET_CURRENT_DISORDER]['model']
        model_handler.save_model(best_model_1, "model_Current Disorder.joblib")
        print(f"Saved Model 1 to outputs/models/model_Current Disorder.joblib")

    model1_correlations = feature_engineer.get_top_correlations_with_target(
        TARGET_CURRENT_DISORDER, n=10
    )
    
    # Model 2: Sought Treatment
    print("\n--- MODEL 2: Sought Professional Treatment ---")
    X2, y2, features2 = feature_engineer.prepare_modeling_features(
        TARGET_SOUGHT_TREATMENT, top_n=10
    )
    model2_results = model_handler.train_model_2(X2, y2)
    
    # Save Model 2
    if model2_results.get('best_model') and model_handler.models.get(TARGET_SOUGHT_TREATMENT):
        best_model_2 = model_handler.models[TARGET_SOUGHT_TREATMENT]['model']
        model_handler.save_model(best_model_2, "model_Sought Treatment.joblib")
        print(f"Saved Model 2 to outputs/models/model_Sought Treatment.joblib")

    model2_correlations = feature_engineer.get_top_correlations_with_target(
        TARGET_SOUGHT_TREATMENT, n=10
    )
    
    results['modeling'] = {
        'model_1': {
            'target': TARGET_CURRENT_DISORDER,
            'features': features1,
            'correlations': model1_correlations,
            'results': model1_results
        },
        'model_2': {
            'target': TARGET_SOUGHT_TREATMENT,
            'features': features2,
            'correlations': model2_correlations,
            'results': model2_results
        }
    }
    
    # =========================================================================
    # STEP 4: CLUSTERING (WORKER PROFILING)
    # =========================================================================
    print("\n\n" + "#"*70)
    print("# PHASE 4: CLUSTERING (WORKER PROFILING)")
    print("#"*70)
    
    clustering = WorkerProfileClustering(df)
    
    # Evaluate different algorithms
    clustering.evaluate_clustering_algorithms()
    
    # Fit best clustering
    cluster_labels = clustering.fit_best_clustering()
    
    # Analyze cluster profiles
    cluster_profiles = clustering.analyze_cluster_profiles()
    
    # Get top features per cluster
    top_features_per_cluster = clustering.get_top_features_per_cluster()
    
    # Interpret clusters
    cluster_interpretations = clustering.interpret_clusters()
    
    results['clustering'] = {
        'labels': cluster_labels,
        'profiles': cluster_profiles,
        'top_features': top_features_per_cluster,
        'interpretations': cluster_interpretations,
        'algorithm': clustering.best_algorithm
    }
    
    # =========================================================================
    # STEP 5: VISUALIZATIONS
    # =========================================================================
    if generate_visualizations:
        print("\n\n" + "#"*70)
        print("# PHASE 5: GENERATING VISUALIZATIONS")
        print("#"*70)
        
        visualizer = Visualizer()
        visualizer.create_all_visualizations(
            df=df,
            index_df=index_df,
            feature_correlations=feature_correlations,
            model_results=model_handler.results,
            cluster_profiles=cluster_profiles,
            cluster_labels=cluster_labels
        )
    
    # =========================================================================
    # STEP 6: GENERATE EXCEL OUTPUT
    # =========================================================================
    print("\n\n" + "#"*70)
    print("# PHASE 6: GENERATING EXCEL SUBMISSION")
    print("#"*70)
    
    excel_generator = ExcelOutputGenerator()
    
    # Add feature engineering results
    excel_generator.add_feature_correlations(
        mental_health_support=feature_correlations['mental_health_support'],
        workplace_stigma=feature_correlations['workplace_stigma'],
        organizational_openness=feature_correlations['organizational_openness']
    )
    
    # Add model results
    excel_generator.add_model_results(
        model1_correlations=model1_correlations,
        model1_f1=model1_results['best_f1'],
        model2_correlations=model2_correlations,
        model2_f1=model2_results['best_f1']
    )
    
    # Add clustering results
    excel_generator.add_clustering_results(top_features_per_cluster)
    
    # Generate files
    submission_path = excel_generator.generate_submission_excel()
    detailed_path = excel_generator.generate_detailed_report()
    
    # Print summary
    excel_generator.print_summary()
    
    results['output_files'] = {
        'submission': submission_path,
        'detailed_report': detailed_path,
        'cleaned_data': cleaned_data_path
    }
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n\n" + "="*70)
    print("="*70)
    print("   ANALYSIS COMPLETE!")
    print("="*70)
    print("="*70)
    
    print("\n📊 KEY RESULTS:")
    print(f"\n  Model 1 (Current Disorder) F1 Score: {model1_results['best_f1']:.4f}")
    print(f"  Model 2 (Sought Treatment) F1 Score: {model2_results['best_f1']:.4f}")
    print(f"  Best Clustering Algorithm: {clustering.best_algorithm}")
    
    print("\n📁 OUTPUT FILES:")
    print(f"  • Submission Excel: {submission_path}")
    print(f"  • Detailed Report: {detailed_path}")
    print(f"  • Cleaned Data: {cleaned_data_path}")
    if generate_visualizations:
        print(f"  • Visualizations: {os.path.join(OUTPUT_DIR, 'visualizations')}")
    
    print("\n" + "="*70)
    
    return results


def main():
    """Main entry point"""
    # Default data path - adjust if needed
    # Default data path - check current directory first
    current_dir = os.path.dirname(os.path.abspath(__file__))
    default_data_path = os.path.join(current_dir, 'mental_health.csv')
    
    # Check if data file exists
    if not os.path.exists(default_data_path):
        # Try parent directory
        parent_path = os.path.join(os.path.dirname(current_dir), 'mental_health.csv')
        if os.path.exists(parent_path):
            default_data_path = parent_path
        else:
            print(f"Error: Could not find data file at {default_data_path} or {parent_path}")
            print("Please provide the path to mental_health.csv as an argument:")
            print("  python main.py <path_to_mental_health.csv>")
            return
    
    # Allow command line argument for data path
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = default_data_path
    
    # Run analysis
    results = run_full_analysis(data_path)
    
    return results


if __name__ == "__main__":
    main()
