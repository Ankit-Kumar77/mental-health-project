"""
Clustering Module for Worker Profiling
Applies clustering techniques to identify distinct employee profiles
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

from .config import N_CLUSTERS, RANDOM_STATE


class WorkerProfileClustering:
    """
    Handles clustering analysis for identifying worker profiles
    """
    
    def __init__(self, df: pd.DataFrame, feature_columns: List[str] = None):
        """
        Initialize clustering with preprocessed DataFrame
        
        Args:
            df: Preprocessed DataFrame
            feature_columns: Optional list of features to use for clustering
        """
        self.df = df
        self.feature_columns = feature_columns
        self.scaler = StandardScaler()
        self.labels = None
        self.cluster_centers = None
        self.cluster_profiles = {}
        self.best_algorithm = None
        self.evaluation_results = {}
        
    def _get_clustering_features(self) -> pd.DataFrame:
        """Get features suitable for clustering"""
        if self.feature_columns is not None:
            available_cols = [col for col in self.feature_columns if col in self.df.columns]
            return self.df[available_cols]
        
        # Default: use numeric columns excluding IDs and free text
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_patterns = ['Why or why not', 'Unnamed', 'What country', 'What US state',
                          'If maybe', 'If so,', 'condition(s)', 'What is your age']
        
        # Filter columns
        feature_cols = [col for col in numeric_cols 
                       if not any(pattern in col for pattern in exclude_patterns)]
        
        X = self.df[feature_cols].copy()
        
        # Drop columns with all NaNs
        X = X.dropna(axis=1, how='all')
        
        # Fill remaining NaNs with 0 (if median is NaN)
        X = X.fillna(0)
        
        return X

    
    def evaluate_clustering_algorithms(self) -> Dict[str, Dict]:
        """
        Evaluate different clustering algorithms
        
        Returns:
            Dictionary with evaluation metrics for each algorithm
        """
        print("\n" + "="*60)
        print("Evaluating Clustering Algorithms")
        print("="*60)
        
        # Get and scale features
        X = self._get_clustering_features()
        X = X.fillna(X.median())
        X_scaled = self.scaler.fit_transform(X)
        
        results = {}
        
        # KMeans
        print("\n  Testing KMeans...")
        kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
        labels_kmeans = kmeans.fit_predict(X_scaled)
        results['KMeans'] = self._evaluate_clustering(X_scaled, labels_kmeans)
        results['KMeans']['labels'] = labels_kmeans
        print(f"    Silhouette Score: {results['KMeans']['silhouette']:.4f}")
        
        # Agglomerative Clustering
        print("\n  Testing Agglomerative Clustering...")
        agglo = AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage='ward')
        labels_agglo = agglo.fit_predict(X_scaled)
        results['Agglomerative'] = self._evaluate_clustering(X_scaled, labels_agglo)
        results['Agglomerative']['labels'] = labels_agglo
        print(f"    Silhouette Score: {results['Agglomerative']['silhouette']:.4f}")
        
        # Find best algorithm (highest silhouette score)
        best_algo = max(results.keys(), key=lambda x: results[x]['silhouette'])
        
        print(f"\n  Best Algorithm: {best_algo}")
        print(f"  Silhouette Score: {results[best_algo]['silhouette']:.4f}")
        
        self.best_algorithm = best_algo
        self.evaluation_results = results
        
        return results
    
    def _evaluate_clustering(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate clustering quality using multiple metrics
        
        Args:
            X: Scaled feature matrix
            labels: Cluster labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Filter out noise points for DBSCAN (label = -1)
        mask = labels != -1
        if mask.sum() < 2:
            return {'silhouette': -1, 'calinski_harabasz': 0, 'davies_bouldin': float('inf')}
        
        return {
            'silhouette': silhouette_score(X[mask], labels[mask]),
            'calinski_harabasz': calinski_harabasz_score(X[mask], labels[mask]),
            'davies_bouldin': davies_bouldin_score(X[mask], labels[mask])
        }
    
    def fit_best_clustering(self) -> np.ndarray:
        """
        Fit the best clustering algorithm and return labels
        
        Returns:
            Array of cluster labels
        """
        if self.best_algorithm is None:
            self.evaluate_clustering_algorithms()
        
        print("\n" + "="*60)
        print(f"Fitting {self.best_algorithm} Clustering")
        print("="*60)
        
        # Get and scale features
        X = self._get_clustering_features()
        X = X.fillna(X.median())
        X_scaled = self.scaler.fit_transform(X)
        
        # Use stored labels from evaluation
        self.labels = self.evaluation_results[self.best_algorithm]['labels']
        
        # Store cluster centers for KMeans
        if self.best_algorithm == 'KMeans':
            kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
            kmeans.fit(X_scaled)
            self.cluster_centers = kmeans.cluster_centers_
        
        # Add labels to DataFrame
        self.df['cluster'] = self.labels
        
        print(f"\nCluster Distribution:")
        cluster_counts = pd.Series(self.labels).value_counts().sort_index()
        for cluster_id, count in cluster_counts.items():
            print(f"  Cluster {cluster_id}: {count} workers ({100*count/len(self.labels):.1f}%)")
        
        return self.labels
    
    def analyze_cluster_profiles(self) -> Dict[int, Dict]:
        """
        Analyze characteristics of each cluster
        
        Returns:
            Dictionary with cluster profiles
        """
        if self.labels is None:
            self.fit_best_clustering()
        
        print("\n" + "="*60)
        print("Analyzing Cluster Profiles")
        print("="*60)
        
        feature_cols = self._get_clustering_features().columns.tolist()
        
        for cluster_id in range(N_CLUSTERS):
            cluster_mask = self.labels == cluster_id
            cluster_data = self.df[cluster_mask][feature_cols]
            
            # Calculate mean values for each feature
            cluster_means = cluster_data.mean()
            
            # Compare to overall mean
            overall_means = self.df[feature_cols].mean()
            differences = cluster_means - overall_means
            
            # Get top distinctive features (largest absolute differences)
            top_features = differences.abs().sort_values(ascending=False).head(10)
            
            self.cluster_profiles[cluster_id] = {
                'size': cluster_mask.sum(),
                'percentage': 100 * cluster_mask.sum() / len(self.labels),
                'means': cluster_means.to_dict(),
                'top_distinctive_features': [
                    (feat, cluster_means[feat], differences[feat]) 
                    for feat in top_features.index[:3]  # Top 3 for submission
                ]
            }
            
            print(f"\n  Cluster {cluster_id}:")
            print(f"    Size: {self.cluster_profiles[cluster_id]['size']} "
                  f"({self.cluster_profiles[cluster_id]['percentage']:.1f}%)")
            print(f"    Top 3 Distinctive Features:")
            for feat, mean, diff in self.cluster_profiles[cluster_id]['top_distinctive_features']:
                direction = "higher" if diff > 0 else "lower"
                print(f"      - {feat[:50]}...")
                print(f"        (Mean: {mean:.3f}, {abs(diff):.3f} {direction} than average)")
        
        return self.cluster_profiles
    
    def get_top_features_per_cluster(self) -> Dict[int, List[str]]:
        """
        Get top 3 most important/distinctive features for each cluster
        
        Returns:
            Dictionary mapping cluster ID to list of top 3 feature names
        """
        if not self.cluster_profiles:
            self.analyze_cluster_profiles()
        
        top_features = {}
        for cluster_id, profile in self.cluster_profiles.items():
            top_features[cluster_id] = [
                feat for feat, _, _ in profile['top_distinctive_features']
            ]
        
        return top_features
    
    def get_cluster_summary(self) -> pd.DataFrame:
        """
        Get summary statistics for each cluster
        
        Returns:
            DataFrame with cluster summaries
        """
        if not self.cluster_profiles:
            self.analyze_cluster_profiles()
        
        summary_data = []
        for cluster_id, profile in self.cluster_profiles.items():
            summary_data.append({
                'cluster': cluster_id,
                'size': profile['size'],
                'percentage': profile['percentage'],
                'top_feature_1': profile['top_distinctive_features'][0][0] if len(profile['top_distinctive_features']) > 0 else '',
                'top_feature_2': profile['top_distinctive_features'][1][0] if len(profile['top_distinctive_features']) > 1 else '',
                'top_feature_3': profile['top_distinctive_features'][2][0] if len(profile['top_distinctive_features']) > 2 else '',
            })
        
        return pd.DataFrame(summary_data)
    
    def interpret_clusters(self) -> Dict[int, str]:
        """
        Provide interpretable names/descriptions for each cluster
        
        Returns:
            Dictionary mapping cluster ID to interpretation
        """
        if not self.cluster_profiles:
            self.analyze_cluster_profiles()
        
        interpretations = {}
        
        for cluster_id, profile in self.cluster_profiles.items():
            # Analyze key characteristics
            means = profile['means']
            
            # Get relevant scores if available
            current_disorder = means.get('Do you currently have a mental health disorder?', 0.5)
            sought_treatment = means.get('Have you ever sought treatment for a mental health issue from a mental health professional?', 0.5)
            productivity_affected = means.get('Do you believe your productivity is ever affected by a mental health issue?', 0.5)
            
            # Generate interpretation based on characteristics
            if current_disorder > 0.6 and sought_treatment > 0.6:
                interpretations[cluster_id] = "High-Risk, Treatment-Seeking Workers"
            elif current_disorder > 0.6 and sought_treatment < 0.4:
                interpretations[cluster_id] = "High-Risk, Untreated Workers"
            elif current_disorder < 0.4 and productivity_affected < 0.4:
                interpretations[cluster_id] = "Low-Risk, High-Functioning Workers"
            else:
                interpretations[cluster_id] = f"Mixed-Profile Workers (Cluster {cluster_id})"
        
        print("\n" + "="*60)
        print("Cluster Interpretations")
        print("="*60)
        for cluster_id, interpretation in interpretations.items():
            print(f"  Cluster {cluster_id}: {interpretation}")
        
        return interpretations
