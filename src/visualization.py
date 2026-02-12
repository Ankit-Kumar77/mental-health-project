"""
Visualization Module for Mental Health Risk Prediction
Creates heatmaps, feature importance plots, and cluster visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os

from .config import VIZ_DIR


class Visualizer:
    """
    Handles all visualization tasks for the mental health prediction project
    """
    
    def __init__(self, output_dir: str = None):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = output_dir or VIZ_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
        
    def create_correlation_heatmap(self, corr_matrix: pd.DataFrame, 
                                   title: str = "Correlation Heatmap",
                                   filename: str = None,
                                   figsize: Tuple[int, int] = (14, 12)) -> plt.Figure:
        """
        Create a correlation heatmap
        
        Args:
            corr_matrix: Correlation matrix DataFrame
            title: Plot title
            filename: Output filename (without extension)
            figsize: Figure size tuple
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Shorten column names for readability
        short_names = [name[:40] + '...' if len(name) > 40 else name 
                      for name in corr_matrix.columns]
        
        sns.heatmap(
            corr_matrix,
            annot=False,
            cmap='RdBu_r',
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax,
            xticklabels=short_names,
            yticklabels=short_names
        )
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(fontsize=8)
        plt.tight_layout()
        
        if filename:
            filepath = os.path.join(self.output_dir, f"{filename}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Saved: {filepath}")
        
        return fig
    
    def create_index_correlation_heatmap(self, df: pd.DataFrame, 
                                         columns: List[str],
                                         title: str,
                                         filename: str = None) -> plt.Figure:
        """
        Create correlation heatmap for a specific index
        
        Args:
            df: DataFrame with encoded data
            columns: List of columns for the index
            title: Plot title
            filename: Output filename
            
        Returns:
            matplotlib Figure object
        """
        # Filter to available columns
        available_cols = [col for col in columns if col in df.columns]
        
        if len(available_cols) < 2:
            print(f"Not enough columns for heatmap: {title}")
            return None
        
        corr_matrix = df[available_cols].corr()
        
        return self.create_correlation_heatmap(
            corr_matrix, title=title, filename=filename,
            figsize=(12, 10)
        )
    
    def create_feature_importance_plot(self, feature_importance: List[Tuple[str, float]],
                                       title: str = "Feature Importance",
                                       filename: str = None,
                                       top_n: int = 10) -> plt.Figure:
        """
        Create horizontal bar plot of feature importance
        
        Args:
            feature_importance: List of (feature_name, importance) tuples
            title: Plot title
            filename: Output filename
            top_n: Number of top features to show
            
        Returns:
            matplotlib Figure object
        """
        # Get top N features
        top_features = feature_importance[:top_n]
        
        features = [f[0][:50] + '...' if len(f[0]) > 50 else f[0] for f in top_features]
        importances = [f[1] for f in top_features]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(features))
        bars = ax.barh(y_pos, importances, color=sns.color_palette("viridis", len(features)))
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel('Importance')
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Add value labels
        for i, (bar, imp) in enumerate(zip(bars, importances)):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{imp:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if filename:
            filepath = os.path.join(self.output_dir, f"{filename}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Saved: {filepath}")
        
        return fig
    
    def create_cluster_distribution_plot(self, labels: np.ndarray,
                                         title: str = "Cluster Distribution",
                                         filename: str = None) -> plt.Figure:
        """
        Create pie chart showing cluster distribution
        
        Args:
            labels: Cluster labels array
            title: Plot title
            filename: Output filename
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        cluster_counts = pd.Series(labels).value_counts().sort_index()
        colors = sns.color_palette("Set2", len(cluster_counts))
        
        wedges, texts, autotexts = ax.pie(
            cluster_counts.values,
            labels=[f'Cluster {i}' for i in cluster_counts.index],
            autopct='%1.1f%%',
            colors=colors,
            explode=[0.02] * len(cluster_counts),
            shadow=True
        )
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Add legend with counts
        legend_labels = [f'Cluster {i}: {count} workers' 
                        for i, count in cluster_counts.items()]
        ax.legend(wedges, legend_labels, loc='center left', bbox_to_anchor=(1, 0.5))
        
        plt.tight_layout()
        
        if filename:
            filepath = os.path.join(self.output_dir, f"{filename}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Saved: {filepath}")
        
        return fig
    
    def create_cluster_profile_plot(self, cluster_profiles: Dict[int, Dict],
                                    title: str = "Cluster Profiles Comparison",
                                    filename: str = None) -> plt.Figure:
        """
        Create bar plot comparing cluster profiles
        
        Args:
            cluster_profiles: Dictionary with cluster profile data
            title: Plot title
            filename: Output filename
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Get common features across clusters
        all_features = set()
        for profile in cluster_profiles.values():
            for feat, _, _ in profile['top_distinctive_features']:
                all_features.add(feat)
        
        # Limit to top features
        features = list(all_features)[:6]
        
        x = np.arange(len(features))
        width = 0.25
        
        colors = sns.color_palette("Set2", len(cluster_profiles))
        
        for i, (cluster_id, profile) in enumerate(cluster_profiles.items()):
            means = profile['means']
            values = [means.get(feat, 0) for feat in features]
            offset = (i - len(cluster_profiles)/2 + 0.5) * width
            ax.bar(x + offset, values, width, label=f'Cluster {cluster_id}', color=colors[i])
        
        ax.set_xlabel('Features')
        ax.set_ylabel('Mean Value')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        
        # Shorten feature names
        short_names = [f[:30] + '...' if len(f) > 30 else f for f in features]
        ax.set_xticklabels(short_names, rotation=45, ha='right')
        ax.legend()
        
        plt.tight_layout()
        
        if filename:
            filepath = os.path.join(self.output_dir, f"{filename}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Saved: {filepath}")
        
        return fig
    
    def create_model_comparison_plot(self, results: Dict[str, Dict],
                                     title: str = "Model Performance Comparison",
                                     filename: str = None) -> plt.Figure:
        """
        Create bar plot comparing model performances
        
        Args:
            results: Dictionary with model results
            title: Plot title
            filename: Output filename
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        models = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        x = np.arange(len(models))
        width = 0.2
        
        colors = sns.color_palette("viridis", len(metrics))
        
        for i, metric in enumerate(metrics):
            values = [results[model][metric] for model in models]
            offset = (i - len(metrics)/2 + 0.5) * width
            ax.bar(x + offset, values, width, label=metric.replace('_', ' ').title(),
                  color=colors[i])
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        
        if filename:
            filepath = os.path.join(self.output_dir, f"{filename}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Saved: {filepath}")
        
        return fig
    
    def create_index_distribution_plot(self, index_df: pd.DataFrame,
                                       title: str = "Index Distributions",
                                       filename: str = None) -> plt.Figure:
        """
        Create distribution plots for composite indexes
        
        Args:
            index_df: DataFrame with index values
            title: Plot title
            filename: Output filename
            
        Returns:
            matplotlib Figure object
        """
        n_indexes = len(index_df.columns)
        fig, axes = plt.subplots(1, n_indexes, figsize=(5*n_indexes, 5))
        
        if n_indexes == 1:
            axes = [axes]
        
        colors = sns.color_palette("Set2", n_indexes)
        
        for ax, (col, color) in zip(axes, zip(index_df.columns, colors)):
            sns.histplot(index_df[col].dropna(), kde=True, ax=ax, color=color)
            ax.set_title(col.replace('_', ' ').title(), fontsize=12)
            ax.set_xlabel('Score')
            ax.set_ylabel('Count')
        
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if filename:
            filepath = os.path.join(self.output_dir, f"{filename}.png")
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Saved: {filepath}")
        
        return fig
    
    def create_all_visualizations(self, 
                                  df: pd.DataFrame,
                                  index_df: pd.DataFrame,
                                  feature_correlations: Dict,
                                  model_results: Dict,
                                  cluster_profiles: Dict,
                                  cluster_labels: np.ndarray):
        """
        Generate all visualizations for the project
        
        Args:
            df: Preprocessed DataFrame
            index_df: DataFrame with composite indexes
            feature_correlations: Dictionary with correlation results
            model_results: Dictionary with model results
            cluster_profiles: Dictionary with cluster profiles
            cluster_labels: Array of cluster labels
        """
        print("\n" + "#"*60)
        print("# GENERATING VISUALIZATIONS")
        print("#"*60)
        
        # 1. Index distributions
        print("\n[1/6] Creating index distribution plots...")
        self.create_index_distribution_plot(
            index_df, 
            title="Composite Index Distributions",
            filename="index_distributions"
        )
        
        # 2. Cluster distribution
        print("\n[2/6] Creating cluster distribution plot...")
        self.create_cluster_distribution_plot(
            cluster_labels,
            title="Worker Cluster Distribution",
            filename="cluster_distribution"
        )
        
        # 3. Cluster profiles
        print("\n[3/6] Creating cluster profile comparison...")
        self.create_cluster_profile_plot(
            cluster_profiles,
            title="Cluster Profiles Comparison",
            filename="cluster_profiles"
        )
        
        # 4. Model comparisons
        print("\n[4/6] Creating model comparison plots...")
        for target, result in model_results.items():
            short_name = target[:30].replace('?', '').strip()
            self.create_model_comparison_plot(
                result['all_models'],
                title=f"Model Performance: {short_name}...",
                filename=f"model_comparison_{short_name.replace(' ', '_')}"
            )
        
        # 5. Feature importance
        print("\n[5/6] Creating feature importance plots...")
        for target, result in model_results.items():
            short_name = target[:30].replace('?', '').strip()
            self.create_feature_importance_plot(
                result['feature_importance'],
                title=f"Feature Importance: {short_name}...",
                filename=f"feature_importance_{short_name.replace(' ', '_')}"
            )
        
        # 6. Overall correlation heatmap (sample of important features)
        print("\n[6/6] Creating correlation heatmap...")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # Select a subset of important columns
        important_cols = [col for col in numeric_cols 
                        if 'mental health' in col.lower() or 'employer' in col.lower()][:15]
        if len(important_cols) >= 2:
            corr_matrix = df[important_cols].corr()
            self.create_correlation_heatmap(
                corr_matrix,
                title="Key Mental Health Features Correlation",
                filename="correlation_heatmap"
            )
        
        print("\n" + "="*60)
        print(f"All visualizations saved to: {self.output_dir}")
        print("="*60)
        
        plt.close('all')
