"""
Excel Output Generator Module
Generates submission file in the required format
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import os
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

from .config import OUTPUT_DIR, TARGET_CURRENT_DISORDER, TARGET_SOUGHT_TREATMENT


class ExcelOutputGenerator:
    """
    Generates Excel submission file with all results
    """
    
    def __init__(self, output_path: str = None):
        """
        Initialize Excel generator
        
        Args:
            output_path: Path for output Excel file
        """
        self.output_path = output_path or os.path.join(OUTPUT_DIR, 'submission_results.xlsx')
        self.results = {}
        
    def add_feature_correlations(self, 
                                 mental_health_support: List[Tuple[str, str, float]],
                                 workplace_stigma: List[Tuple[str, str, float]],
                                 organizational_openness: List[Tuple[str, str, float]]):
        """
        Add feature engineering correlation results
        
        Args:
            mental_health_support: Top 5 correlations for mental health support index
            workplace_stigma: Top 5 correlations for workplace stigma index
            organizational_openness: Top 5 correlations for organizational openness score
        """
        self.results['feature_engineering'] = {
            'mental_health_support': mental_health_support,
            'workplace_stigma': workplace_stigma,
            'organizational_openness': organizational_openness
        }
    
    def add_model_results(self,
                         model1_correlations: List[Tuple[str, float]],
                         model1_f1: float,
                         model2_correlations: List[Tuple[str, float]],
                         model2_f1: float):
        """
        Add ML model results
        
        Args:
            model1_correlations: Top 10 correlations for model 1
            model1_f1: F1 score for model 1
            model2_correlations: Top 10 correlations for model 2
            model2_f1: F1 score for model 2
        """
        self.results['model_1'] = {
            'correlations': model1_correlations,
            'f1_score': model1_f1
        }
        self.results['model_2'] = {
            'correlations': model2_correlations,
            'f1_score': model2_f1
        }
    
    def add_clustering_results(self, cluster_features: Dict[int, List[str]]):
        """
        Add clustering results
        
        Args:
            cluster_features: Dictionary mapping cluster ID to top 3 features
        """
        self.results['clustering'] = cluster_features
    
    def generate_submission_excel(self) -> str:
        """
        Generate the submission Excel file in required format
        
        Returns:
            Path to generated file
        """
        print("\n" + "="*60)
        print("Generating Excel Submission File")
        print("="*60)
        
        # Create DataFrame in submission format
        data = {}
        
        # Feature Engineering - Mental Health Support (5 pairs)
        mhs_corrs = self.results.get('feature_engineering', {}).get('mental_health_support', [])
        for i in range(5):
            if i < len(mhs_corrs):
                data[f'features mental health support {i+1}a'] = [mhs_corrs[i][0]]
                data[f'features mental health support {i+1}b'] = [mhs_corrs[i][1]]
            else:
                data[f'features mental health support {i+1}a'] = ['']
                data[f'features mental health support {i+1}b'] = ['']
        
        # Feature Engineering - Workplace Stigma (5 pairs)
        ws_corrs = self.results.get('feature_engineering', {}).get('workplace_stigma', [])
        for i in range(5):
            if i < len(ws_corrs):
                data[f'features workplace stigma {i+1}a'] = [ws_corrs[i][0]]
                data[f'features workplace stigma {i+1}b'] = [ws_corrs[i][1]]
            else:
                data[f'features workplace stigma {i+1}a'] = ['']
                data[f'features workplace stigma {i+1}b'] = ['']
        
        # Feature Engineering - Organizational Openness (5 pairs)
        oo_corrs = self.results.get('feature_engineering', {}).get('organizational_openness', [])
        for i in range(5):
            if i < len(oo_corrs):
                data[f'features organizational openness {i+1}a'] = [oo_corrs[i][0]]
                data[f'features organizational openness {i+1}b'] = [oo_corrs[i][1]]
            else:
                data[f'features organizational openness {i+1}a'] = ['']
                data[f'features organizational openness {i+1}b'] = ['']
        
        # Model 1 - Current Mental Health Disorder (10 correlations + F1)
        m1_corrs = self.results.get('model_1', {}).get('correlations', [])
        for i in range(10):
            col_name = f'Do you currently have a mental health disorder? corr {i+1}'
            if i < len(m1_corrs):
                data[col_name] = [m1_corrs[i][0]]
            else:
                data[col_name] = ['']
        data['Do you currently have a mental health disorder? f1 score'] = [
            self.results.get('model_1', {}).get('f1_score', 0)
        ]
        
        # Model 2 - Sought Treatment (10 correlations + F1)
        m2_corrs = self.results.get('model_2', {}).get('correlations', [])
        for i in range(10):
            col_name = f'Have you ever sought treatment for a mental health issue from a mental health professional? corr {i+1}'
            if i < len(m2_corrs):
                data[col_name] = [m2_corrs[i][0]]
            else:
                data[col_name] = ['']
        data['Have you ever sought treatment for a mental health issue from a mental health professional? f1 score'] = [
            self.results.get('model_2', {}).get('f1_score', 0)
        ]
        
        # Clustering - 3 clusters with 3 features each
        cluster_data = self.results.get('clustering', {})
        for cluster_id in range(3):
            features = cluster_data.get(cluster_id, ['', '', ''])
            for j in range(3):
                col_name = f'cluster {cluster_id} {j+1}'
                data[col_name] = [features[j] if j < len(features) else '']
        
        # Create DataFrame and save
        df = pd.DataFrame(data)
        df.to_excel(self.output_path, index=False)
        
        print(f"\nSubmission file saved to: {self.output_path}")
        print(f"Total columns: {len(df.columns)}")
        
        return self.output_path
    
    def generate_detailed_report(self, report_path: str = None) -> str:
        """
        Generate a detailed Excel report with multiple sheets
        
        Args:
            report_path: Path for detailed report
            
        Returns:
            Path to generated file
        """
        report_path = report_path or os.path.join(OUTPUT_DIR, 'detailed_results.xlsx')
        
        with pd.ExcelWriter(report_path, engine='openpyxl') as writer:
            # Sheet 1: Feature Engineering Summary
            fe_data = []
            for index_name, corrs in self.results.get('feature_engineering', {}).items():
                for i, (col1, col2, corr) in enumerate(corrs, 1):
                    fe_data.append({
                        'Index': index_name.replace('_', ' ').title(),
                        'Rank': i,
                        'Feature 1': col1,
                        'Feature 2': col2,
                        'Correlation': round(corr, 4)
                    })
            if fe_data:
                pd.DataFrame(fe_data).to_excel(writer, sheet_name='Feature Engineering', index=False)
            
            # Sheet 2: Model 1 Results
            m1_data = []
            m1_corrs = self.results.get('model_1', {}).get('correlations', [])
            for i, (feat, corr) in enumerate(m1_corrs, 1):
                m1_data.append({
                    'Rank': i,
                    'Feature': feat,
                    'Correlation': round(corr, 4)
                })
            if m1_data:
                df_m1 = pd.DataFrame(m1_data)
                df_m1.to_excel(writer, sheet_name='Model 1 - Current Disorder', index=False)
                # Add F1 score
                ws = writer.sheets['Model 1 - Current Disorder']
                ws.cell(row=len(m1_data)+3, column=1, value='F1 Score:')
                ws.cell(row=len(m1_data)+3, column=2, 
                       value=round(self.results.get('model_1', {}).get('f1_score', 0), 4))
            
            # Sheet 3: Model 2 Results
            m2_data = []
            m2_corrs = self.results.get('model_2', {}).get('correlations', [])
            for i, (feat, corr) in enumerate(m2_corrs, 1):
                m2_data.append({
                    'Rank': i,
                    'Feature': feat,
                    'Correlation': round(corr, 4)
                })
            if m2_data:
                df_m2 = pd.DataFrame(m2_data)
                df_m2.to_excel(writer, sheet_name='Model 2 - Treatment', index=False)
                ws = writer.sheets['Model 2 - Treatment']
                ws.cell(row=len(m2_data)+3, column=1, value='F1 Score:')
                ws.cell(row=len(m2_data)+3, column=2,
                       value=round(self.results.get('model_2', {}).get('f1_score', 0), 4))
            
            # Sheet 4: Clustering Results
            cluster_data = []
            for cluster_id, features in self.results.get('clustering', {}).items():
                for i, feat in enumerate(features, 1):
                    cluster_data.append({
                        'Cluster': cluster_id,
                        'Feature Rank': i,
                        'Feature': feat
                    })
            if cluster_data:
                pd.DataFrame(cluster_data).to_excel(writer, sheet_name='Clustering', index=False)
        
        print(f"\nDetailed report saved to: {report_path}")
        return report_path
    
    def print_summary(self):
        """Print a summary of all results"""
        print("\n" + "#"*60)
        print("# RESULTS SUMMARY")
        print("#"*60)
        
        # Feature Engineering
        print("\n## Feature Engineering")
        for index_name, corrs in self.results.get('feature_engineering', {}).items():
            print(f"\n  {index_name.replace('_', ' ').title()}:")
            for i, (col1, col2, corr) in enumerate(corrs[:3], 1):
                print(f"    {i}. {col1[:40]}... <-> {col2[:40]}... (r={corr:.3f})")
        
        # Models
        print("\n## ML Models")
        m1_f1 = self.results.get('model_1', {}).get('f1_score', 0)
        m2_f1 = self.results.get('model_2', {}).get('f1_score', 0)
        print(f"  Model 1 (Current Disorder) F1 Score: {m1_f1:.4f}")
        print(f"  Model 2 (Sought Treatment) F1 Score: {m2_f1:.4f}")
        
        # Clustering
        print("\n## Clustering")
        for cluster_id, features in self.results.get('clustering', {}).items():
            print(f"  Cluster {cluster_id}: {', '.join(f[:30]+'...' for f in features[:2])}")
