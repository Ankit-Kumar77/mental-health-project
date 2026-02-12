"""
Data Preprocessing Module for Mental Health Risk Prediction
Handles data cleaning, missing value imputation, and encoding
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from .config import (
    YES_NO_MAPPING, YES_NO_EXTENDED_MAPPING, EASE_MAPPING, FREQUENCY_MAPPING,
    OPENNESS_MAPPING, PREVIOUS_EMPLOYERS_MAPPING, PREVIOUS_EMPLOYERS_AWARE_MAPPING,
    ANONYMITY_PREVIOUS_MAPPING, PREVIOUS_COWORKERS_MAPPING, CONSEQUENCES_PREVIOUS_MAPPING,
    REVEAL_MAPPING, IMPACT_MAPPING, CAREER_HURT_MAPPING, COWORKER_VIEW_MAPPING,
    PRODUCTIVITY_PERCENTAGE_MAPPING, COMPANY_SIZE_MAPPING, REMOTE_WORK_MAPPING
)


class DataPreprocessor:
    """
    Handles all data preprocessing tasks including:
    - Loading and initial cleaning
    - Missing value handling
    - Categorical encoding
    - Feature normalization
    """
    
    def __init__(self):
        self.df = None
        self.df_encoded = None
        self.column_mappings = self._setup_column_mappings()
        
    def _setup_column_mappings(self) -> Dict[str, Dict]:
        """Setup column-specific encoding mappings based on question types"""
        return {
            # Current employer - mental health support
            "Does your employer provide mental health benefits as part of healthcare coverage?": YES_NO_MAPPING,
            "Do you know the options for mental health care available under your employer-provided coverage?": YES_NO_EXTENDED_MAPPING,
            "Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?": YES_NO_MAPPING,
            "Does your employer offer resources to learn more about mental health concerns and options for seeking help?": YES_NO_MAPPING,
            "Is your anonymity protected if you choose to take advantage of mental health or substance abuse treatment resources provided by your employer?": YES_NO_MAPPING,
            "If a mental health issue prompted you to request a medical leave from work, asking for that leave would be:": EASE_MAPPING,
            "Do you feel that your employer takes mental health as seriously as physical health?": YES_NO_MAPPING,
            
            # Workplace stigma - current
            "Do you think that discussing a mental health disorder with your employer would have negative consequences?": YES_NO_MAPPING,
            "Do you think that discussing a physical health issue with your employer would have negative consequences?": YES_NO_MAPPING,
            "Have you heard of or observed negative consequences for co-workers who have been open about mental health issues in your workplace?": YES_NO_MAPPING,
            
            # Openness - current
            "Would you feel comfortable discussing a mental health disorder with your coworkers?": YES_NO_MAPPING,
            "Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?": YES_NO_MAPPING,
            
            # Medical coverage
            "Do you have medical coverage (private insurance or state-provided) which includes treatment of  mental health issues?": YES_NO_MAPPING,
            "Do you know local or online resources to seek help for a mental health disorder?": YES_NO_EXTENDED_MAPPING,
            
            # Reveal to clients/coworkers
            "If you have been diagnosed or treated for a mental health disorder, do you ever reveal this to clients or business contacts?": REVEAL_MAPPING,
            "If you have revealed a mental health issue to a client or business contact, do you believe this has impacted you negatively?": IMPACT_MAPPING,
            "If you have been diagnosed or treated for a mental health disorder, do you ever reveal this to coworkers or employees?": REVEAL_MAPPING,
            "If you have revealed a mental health issue to a coworker or employee, do you believe this has impacted you negatively?": IMPACT_MAPPING,
            
            # Productivity
            "Do you believe your productivity is ever affected by a mental health issue?": YES_NO_MAPPING,
            "If yes, what percentage of your work time (time performing primary or secondary job functions) is affected by a mental health issue?": PRODUCTIVITY_PERCENTAGE_MAPPING,
            
            # Previous employers
            "Do you have previous employers?": YES_NO_MAPPING,
            "Have your previous employers provided mental health benefits?": PREVIOUS_EMPLOYERS_MAPPING,
            "Were you aware of the options for mental health care provided by your previous employers?": PREVIOUS_EMPLOYERS_AWARE_MAPPING,
            "Did your previous employers ever formally discuss mental health (as part of a wellness campaign or other official communication)?": PREVIOUS_EMPLOYERS_MAPPING,
            "Did your previous employers provide resources to learn more about mental health issues and how to seek help?": PREVIOUS_EMPLOYERS_MAPPING,
            "Was your anonymity protected if you chose to take advantage of mental health or substance abuse treatment resources with previous employers?": ANONYMITY_PREVIOUS_MAPPING,
            
            # Previous employers - stigma
            "Do you think that discussing a mental health disorder with previous employers would have negative consequences?": CONSEQUENCES_PREVIOUS_MAPPING,
            "Do you think that discussing a physical health issue with previous employers would have negative consequences?": CONSEQUENCES_PREVIOUS_MAPPING,
            "Did you hear of or observe negative consequences for co-workers with mental health issues in your previous workplaces?": CONSEQUENCES_PREVIOUS_MAPPING,
            
            # Previous employers - openness
            "Would you have been willing to discuss a mental health issue with your previous co-workers?": PREVIOUS_COWORKERS_MAPPING,
            "Would you have been willing to discuss a mental health issue with your direct supervisor(s)?": PREVIOUS_COWORKERS_MAPPING,
            "Did you feel that your previous employers took mental health as seriously as physical health?": PREVIOUS_EMPLOYERS_MAPPING,
            
            # Interview questions
            "Would you be willing to bring up a physical health issue with a potential employer in an interview?": YES_NO_MAPPING,
            "Would you bring up a mental health issue with a potential employer in an interview?": YES_NO_MAPPING,
            
            # Career impact
            "Do you feel that being identified as a person with a mental health issue would hurt your career?": CAREER_HURT_MAPPING,
            "Do you think that team members/co-workers would view you more negatively if they knew you suffered from a mental health issue?": COWORKER_VIEW_MAPPING,
            
            # Openness to share
            "How willing would you be to share with friends and family that you have a mental illness?": OPENNESS_MAPPING,
            
            # Observations
            "Have you observed or experienced an unsupportive or badly handled response to a mental health issue in your current or previous workplace?": YES_NO_MAPPING,
            "Have your observations of how another individual who discussed a mental health disorder made you less likely to reveal a mental health issue yourself in your current workplace?": YES_NO_MAPPING,
            
            # Family history
            "Do you have a family history of mental illness?": YES_NO_MAPPING,
            
            # Mental health status
            "Have you had a mental health disorder in the past?": YES_NO_MAPPING,
            "Do you currently have a mental health disorder?": YES_NO_MAPPING,
            "Have you been diagnosed with a mental health condition by a medical professional?": YES_NO_MAPPING,
            "Have you ever sought treatment for a mental health issue from a mental health professional?": YES_NO_MAPPING,
            
            # Work interference
            "If you have a mental health issue, do you feel that it interferes with your work when being treated effectively?": FREQUENCY_MAPPING,
            "If you have a mental health issue, do you feel that it interferes with your work when NOT being treated effectively?": FREQUENCY_MAPPING,
            
            # Demographics
            "How many employees does your company or organization have?": COMPANY_SIZE_MAPPING,
            "Do you work remotely?": REMOTE_WORK_MAPPING,
            "Is your employer primarily a tech company/organization?": YES_NO_MAPPING,
            "Is your primary role within your company related to tech/IT?": YES_NO_MAPPING,
            "Are you self-employed?": YES_NO_MAPPING,
        }
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load the mental health survey data from CSV"""
        self.df = pd.read_csv(filepath)
        print(f"Data loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df
    
    def get_column_info(self) -> pd.DataFrame:
        """Get information about all columns including unique values"""
        info = []
        for col in self.df.columns:
            info.append({
                'column': col,
                'dtype': str(self.df[col].dtype),
                'non_null': self.df[col].notna().sum(),
                'null_count': self.df[col].isna().sum(),
                'unique_count': self.df[col].nunique(),
                'sample_values': str(self.df[col].dropna().unique()[:5].tolist())
            })
        return pd.DataFrame(info)
    
    def clean_data(self) -> pd.DataFrame:
        """Clean the raw data by standardizing values"""
        df_clean = self.df.copy()
        
        # Replace common missing value representations
        missing_values = ['', ' ', 'N/A', 'n/a', 'NA', 'na', None, 'NaN']
        df_clean = df_clean.replace(missing_values, np.nan)
        
        # Standardize text values (strip whitespace)
        for col in df_clean.select_dtypes(include=['object']).columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()
            df_clean[col] = df_clean[col].replace('nan', np.nan)
        
        # Clean gender column - standardize common variations
        if 'What is your gender?' in df_clean.columns:
            gender_map = {
                'male': 'Male', 'Male': 'Male', 'M': 'Male', 'm': 'Male',
                'female': 'Female', 'Female': 'Female', 'F': 'Female', 'f': 'Female',
                'Woman': 'Female', 'woman': 'Female',
                'Man': 'Male', 'man': 'Male',
            }
            df_clean['What is your gender?'] = df_clean['What is your gender?'].replace(gender_map)
        
        self.df = df_clean
        print(f"Data cleaned: {df_clean.shape[0]} rows remain")
        return df_clean
    
    def encode_categorical(self) -> pd.DataFrame:
        """Encode all categorical variables using predefined mappings"""
        df_encoded = self.df.copy()
        
        for col, mapping in self.column_mappings.items():
            if col in df_encoded.columns:
                # Apply mapping
                df_encoded[col] = df_encoded[col].map(
                    lambda x: mapping.get(x, np.nan) if pd.notna(x) else np.nan
                )
        
        # Handle numeric columns that might be stored as strings
        numeric_cols = ['What is your age?']
        for col in numeric_cols:
            if col in df_encoded.columns:
                df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')
        
        # Encode gender as binary
        if 'What is your gender?' in df_encoded.columns:
            df_encoded['Gender_Male'] = (df_encoded['What is your gender?'].str.lower().str.contains('male', na=False) & 
                                         ~df_encoded['What is your gender?'].str.lower().str.contains('female', na=False)).astype(float)
            df_encoded['Gender_Female'] = df_encoded['What is your gender?'].str.lower().str.contains('female', na=False).astype(float)
        
        self.df_encoded = df_encoded
        print(f"Categorical encoding complete")
        return df_encoded
    
    def handle_missing_values(self, strategy: str = 'median') -> pd.DataFrame:
        """
        Handle missing values in encoded data
        
        Args:
            strategy: 'median', 'mean', 'mode', or 'drop'
        """
        df_filled = self.df_encoded.copy()
        
        # Get numeric columns only
        numeric_cols = df_filled.select_dtypes(include=[np.number]).columns.tolist()
        
        if strategy == 'median':
            for col in numeric_cols:
                df_filled[col] = df_filled[col].fillna(df_filled[col].median())
        elif strategy == 'mean':
            for col in numeric_cols:
                df_filled[col] = df_filled[col].fillna(df_filled[col].mean())
        elif strategy == 'mode':
            for col in numeric_cols:
                mode_val = df_filled[col].mode()
                if len(mode_val) > 0:
                    df_filled[col] = df_filled[col].fillna(mode_val[0])
        elif strategy == 'drop':
            df_filled = df_filled.dropna(subset=numeric_cols)
        
        self.df_encoded = df_filled
        print(f"Missing values handled using {strategy} strategy")
        return df_filled
    
    def get_numeric_columns(self) -> List[str]:
        """Get list of numeric columns suitable for analysis"""
        if self.df_encoded is None:
            raise ValueError("Data must be encoded first. Call encode_categorical()")
        
        numeric_cols = self.df_encoded.select_dtypes(include=[np.number]).columns.tolist()
        
        # Exclude ID-like columns and free text
        exclude_patterns = ['Unnamed', 'index', 'Why or why not']
        numeric_cols = [col for col in numeric_cols 
                       if not any(pattern in col for pattern in exclude_patterns)]
        
        return numeric_cols
    
    def preprocess_pipeline(self, filepath: str, missing_strategy: str = 'median') -> pd.DataFrame:
        """
        Run the complete preprocessing pipeline
        
        Args:
            filepath: Path to the CSV file
            missing_strategy: Strategy for handling missing values
            
        Returns:
            Preprocessed DataFrame
        """
        print("="*60)
        print("Starting Data Preprocessing Pipeline")
        print("="*60)
        
        # Step 1: Load data
        print("\n[1/4] Loading data...")
        self.load_data(filepath)
        
        # Step 2: Clean data
        print("\n[2/4] Cleaning data...")
        self.clean_data()
        
        # Step 3: Encode categorical variables
        print("\n[3/4] Encoding categorical variables...")
        self.encode_categorical()
        
        # Step 4: Handle missing values
        print("\n[4/4] Handling missing values...")
        self.handle_missing_values(strategy=missing_strategy)
        
        print("\n" + "="*60)
        print("Preprocessing Complete!")
        print(f"Final shape: {self.df_encoded.shape}")
        print("="*60)
        
        return self.df_encoded
    
    def save_cleaned_data(self, filepath: str):
        """Save the cleaned and encoded data to CSV"""
        if self.df_encoded is not None:
            self.df_encoded.to_csv(filepath, index=False)
            print(f"Cleaned data saved to: {filepath}")
        else:
            raise ValueError("No encoded data to save. Run preprocessing first.")
