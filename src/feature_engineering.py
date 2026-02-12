"""
Feature Engineering Module for Mental Health Risk Prediction
Creates composite indexes and analyzes feature correlations
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from itertools import combinations

from .config import (
    MENTAL_HEALTH_SUPPORT_COLUMNS,
    WORKPLACE_STIGMA_COLUMNS,
    ORGANIZATIONAL_OPENNESS_COLUMNS
)


class FeatureEngineer:
    """
    Handles feature engineering tasks including:
    - Creating composite indexes
    - Correlation analysis
    - Feature selection for modeling
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize with preprocessed DataFrame
        
        Args:
            df: Preprocessed DataFrame with encoded values
        """
        self.df = df
        self.index_dataframe = None
        self.correlations = {}
        
    def _get_available_columns(self, column_list: List[str]) -> List[str]:
        """Get columns from list that exist in the DataFrame"""
        return [col for col in column_list if col in self.df.columns]
    
    def _calculate_index(self, columns: List[str], index_name: str) -> pd.Series:
        """
        Calculate composite index from multiple columns
        
        Args:
            columns: List of columns to include
            index_name: Name for the resulting index
            
        Returns:
            Series with the calculated index
        """
        available_cols = self._get_available_columns(columns)
        if not available_cols:
            print(f"Warning: No columns available for {index_name}")
            return pd.Series(index=self.df.index, name=index_name)
        
        # Calculate mean of available columns (ignoring NaN)
        index_values = self.df[available_cols].mean(axis=1, skipna=True)
        index_values.name = index_name
        
        return index_values
    
    def create_mental_health_support_index(self) -> Tuple[pd.Series, List[Tuple[str, str, float]]]:
        """
        Create Mental Health Support Index
        Based on: benefits, resources, anonymity, formal communication
        
        Returns:
            Tuple of (index Series, top 5 correlation pairs)
        """
        print("\n" + "="*60)
        print("Creating Mental Health Support Index")
        print("="*60)
        
        available_cols = self._get_available_columns(MENTAL_HEALTH_SUPPORT_COLUMNS)
        print(f"Available columns: {len(available_cols)}")
        
        # Calculate index
        index = self._calculate_index(MENTAL_HEALTH_SUPPORT_COLUMNS, 'mental_health_support_index')
        
        # Get top 5 correlations within these columns
        top_correlations = self._get_top_correlations(available_cols, n=5)
        
        print(f"\nTop 5 Correlation Pairs:")
        for i, (col1, col2, corr) in enumerate(top_correlations, 1):
            print(f"  {i}. {corr:.4f}: '{col1[:50]}...' <-> '{col2[:50]}...'")
        
        self.correlations['mental_health_support'] = top_correlations
        
        return index, top_correlations
    
    def create_workplace_stigma_index(self) -> Tuple[pd.Series, List[Tuple[str, str, float]]]:
        """
        Create Workplace Stigma Index
        Based on: fear of negative consequences, observed discrimination
        
        Returns:
            Tuple of (index Series, top 5 correlation pairs)
        """
        print("\n" + "="*60)
        print("Creating Workplace Stigma Index")
        print("="*60)
        
        available_cols = self._get_available_columns(WORKPLACE_STIGMA_COLUMNS)
        print(f"Available columns: {len(available_cols)}")
        
        # Calculate index
        index = self._calculate_index(WORKPLACE_STIGMA_COLUMNS, 'workplace_stigma_index')
        
        # Get top 5 correlations
        top_correlations = self._get_top_correlations(available_cols, n=5)
        
        print(f"\nTop 5 Correlation Pairs:")
        for i, (col1, col2, corr) in enumerate(top_correlations, 1):
            print(f"  {i}. {corr:.4f}: '{col1[:50]}...' <-> '{col2[:50]}...'")
        
        self.correlations['workplace_stigma'] = top_correlations
        
        return index, top_correlations
    
    def create_organizational_openness_index(self) -> Tuple[pd.Series, List[Tuple[str, str, float]]]:
        """
        Create Organizational Openness Score
        Based on: comfort discussing mental health with managers and peers
        
        Returns:
            Tuple of (index Series, top 5 correlation pairs)
        """
        print("\n" + "="*60)
        print("Creating Organizational Openness Score")
        print("="*60)
        
        available_cols = self._get_available_columns(ORGANIZATIONAL_OPENNESS_COLUMNS)
        print(f"Available columns: {len(available_cols)}")
        
        # Calculate index
        index = self._calculate_index(ORGANIZATIONAL_OPENNESS_COLUMNS, 'organizational_openness_score')
        
        # Get top 5 correlations
        top_correlations = self._get_top_correlations(available_cols, n=5)
        
        print(f"\nTop 5 Correlation Pairs:")
        for i, (col1, col2, corr) in enumerate(top_correlations, 1):
            print(f"  {i}. {corr:.4f}: '{col1[:50]}...' <-> '{col2[:50]}...'")
        
        self.correlations['organizational_openness'] = top_correlations
        
        return index, top_correlations
    
    def _get_top_correlations(self, columns: List[str], n: int = 5) -> List[Tuple[str, str, float]]:
        """
        Get top n correlation pairs from a list of columns
        
        Args:
            columns: List of column names
            n: Number of top pairs to return
            
        Returns:
            List of tuples (col1, col2, correlation)
        """
        if len(columns) < 2:
            return []
        
        # Calculate correlation matrix for these columns only
        corr_matrix = self.df[columns].corr()
        
        # Get all correlation pairs
        correlations = []
        for col1, col2 in combinations(columns, 2):
            corr_value = corr_matrix.loc[col1, col2]
            if pd.notna(corr_value):
                correlations.append((col1, col2, abs(corr_value)))
        
        # Sort by absolute correlation and get top n
        correlations.sort(key=lambda x: x[2], reverse=True)
        
        return correlations[:n]
    
    def get_top_correlations_with_target(self, target_column: str, n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top n features most correlated with a target column
        
        Args:
            target_column: Name of the target column
            n: Number of features to return
            
        Returns:
            List of tuples (feature_name, correlation)
        """
        if target_column not in self.df.columns:
            raise ValueError(f"Target column '{target_column}' not found in DataFrame")
        
        # Get numeric columns only
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target from feature list
        feature_cols = [col for col in numeric_cols if col != target_column]
        
        # Exclude columns with too little variance
        exclude_patterns = ['Why or why not', 'Unnamed', 'What country', 'What US state',
                          'If maybe', 'If so,', 'condition(s)']
        feature_cols = [col for col in feature_cols 
                       if not any(pattern in col for pattern in exclude_patterns)]
        
        # Calculate correlations
        correlations = []
        for col in feature_cols:
            corr = self.df[col].corr(self.df[target_column])
            if pd.notna(corr):
                correlations.append((col, corr))
        
        # Sort by absolute correlation
        correlations.sort(key=lambda x: abs(x[1]), reverse=True)
        
        return correlations[:n]
    
    def create_all_indexes(self) -> pd.DataFrame:
        """
        Create all three composite indexes and return as DataFrame
        
        Returns:
            DataFrame with all indexes
        """
        print("\n" + "#"*60)
        print("# FEATURE ENGINEERING - Creating All Indexes")
        print("#"*60)
        
        # Create each index
        mhs_index, mhs_corr = self.create_mental_health_support_index()
        ws_index, ws_corr = self.create_workplace_stigma_index()
        oo_index, oo_corr = self.create_organizational_openness_index()
        
        # Combine into DataFrame
        self.index_dataframe = pd.DataFrame({
            'mental_health_support_index': mhs_index,
            'workplace_stigma_index': ws_index,
            'organizational_openness_score': oo_index
        })
        
        print("\n" + "="*60)
        print("Index Statistics:")
        print(self.index_dataframe.describe())
        
        return self.index_dataframe
    
    def get_correlation_matrix(self, columns: List[str] = None) -> pd.DataFrame:
        """
        Get correlation matrix for specified columns or all numeric columns
        
        Args:
            columns: Optional list of columns. If None, uses all numeric columns.
            
        Returns:
            Correlation matrix DataFrame
        """
        if columns is None:
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
            # Filter out free-text and ID columns
            exclude_patterns = ['Why or why not', 'Unnamed', 'What country', 'What US state']
            columns = [col for col in numeric_cols 
                      if not any(pattern in col for pattern in exclude_patterns)]
        
        return self.df[columns].corr()
    
    def get_feature_correlations_summary(self) -> Dict:
        """
        Get a summary of all correlation analyses
        
        Returns:
            Dictionary with all correlation results
        """
        return {
            'mental_health_support': self.correlations.get('mental_health_support', []),
            'workplace_stigma': self.correlations.get('workplace_stigma', []),
            'organizational_openness': self.correlations.get('organizational_openness', [])
        }
    
    def prepare_modeling_features(self, target_column: str, top_n: int = 10) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        Prepare features for modeling based on correlation with target
        
        Args:
            target_column: Name of the target column
            top_n: Number of top features to select
            
        Returns:
            Tuple of (feature DataFrame, target Series, list of feature names)
        """
        print(f"\n{'='*60}")
        print(f"Preparing Features for Target: {target_column[:50]}...")
        print("="*60)
        
        # Get top correlated features
        top_features = self.get_top_correlations_with_target(target_column, n=top_n)
        feature_names = [f[0] for f in top_features]
        
        print(f"\nTop {top_n} Correlated Features:")
        for i, (name, corr) in enumerate(top_features, 1):
            print(f"  {i}. {corr:.4f}: {name[:60]}...")
        
        # Create feature matrix
        X = self.df[feature_names].copy()
        y = self.df[target_column].copy()
        
        # Drop rows with missing target
        mask = y.notna()
        X = X[mask]
        y = y[mask]
        
        print(f"\nFeature matrix shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        return X, y, feature_names
