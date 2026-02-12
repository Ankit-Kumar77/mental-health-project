"""
Configuration file for Mental Health Risk Prediction Project
Contains all constants, column mappings, and encoding schemes
"""

import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
VIZ_DIR = os.path.join(OUTPUT_DIR, 'visualizations')

# Random seed for reproducibility
RANDOM_STATE = 42

# Target columns for modeling
TARGET_CURRENT_DISORDER = "Do you currently have a mental health disorder?"
TARGET_SOUGHT_TREATMENT = "Have you ever sought treatment for a mental health issue from a mental health professional?"

# Column groups for indexes
MENTAL_HEALTH_SUPPORT_COLUMNS = [
    "Does your employer provide mental health benefits as part of healthcare coverage?",
    "Do you know the options for mental health care available under your employer-provided coverage?",
    "Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?",
    "Does your employer offer resources to learn more about mental health concerns and options for seeking help?",
    "Is your anonymity protected if you choose to take advantage of mental health or substance abuse treatment resources provided by your employer?",
    "If a mental health issue prompted you to request a medical leave from work, asking for that leave would be:",
    "Do you feel that your employer takes mental health as seriously as physical health?",
    "Do you have medical coverage (private insurance or state-provided) which includes treatment of  mental health issues?",
    "Do you know local or online resources to seek help for a mental health disorder?",
    "Have your previous employers provided mental health benefits?",
    "Were you aware of the options for mental health care provided by your previous employers?",
    "Did your previous employers ever formally discuss mental health (as part of a wellness campaign or other official communication)?",
    "Did your previous employers provide resources to learn more about mental health issues and how to seek help?",
    "Was your anonymity protected if you chose to take advantage of mental health or substance abuse treatment resources with previous employers?",
]

WORKPLACE_STIGMA_COLUMNS = [
    "Do you think that discussing a mental health disorder with your employer would have negative consequences?",
    "Do you think that discussing a physical health issue with your employer would have negative consequences?",
    "Have you heard of or observed negative consequences for co-workers who have been open about mental health issues in your workplace?",
    "Do you think that discussing a mental health disorder with previous employers would have negative consequences?",
    "Do you think that discussing a physical health issue with previous employers would have negative consequences?",
    "Did you hear of or observe negative consequences for co-workers with mental health issues in your previous workplaces?",
    "Do you feel that being identified as a person with a mental health issue would hurt your career?",
    "Do you think that team members/co-workers would view you more negatively if they knew you suffered from a mental health issue?",
    "Have you observed or experienced an unsupportive or badly handled response to a mental health issue in your current or previous workplace?",
    "Have your observations of how another individual who discussed a mental health disorder made you less likely to reveal a mental health issue yourself in your current workplace?",
]

ORGANIZATIONAL_OPENNESS_COLUMNS = [
    "Would you feel comfortable discussing a mental health disorder with your coworkers?",
    "Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?",
    "Would you have been willing to discuss a mental health issue with your previous co-workers?",
    "Would you have been willing to discuss a mental health issue with your direct supervisor(s)?",
    "Would you be willing to bring up a physical health issue with a potential employer in an interview?",
    "Would you bring up a mental health issue with a potential employer in an interview?",
    "How willing would you be to share with friends and family that you have a mental illness?",
    "If you have been diagnosed or treated for a mental health disorder, do you ever reveal this to clients or business contacts?",
    "If you have been diagnosed or treated for a mental health disorder, do you ever reveal this to coworkers or employees?",
]

# Encoding mappings for categorical variables
YES_NO_MAPPING = {
    'Yes': 1,
    'No': 0,
    "I don't know": 0.5,
    'Maybe': 0.5,
    'N/A': None,
    'Not applicable to me': None,
    'Not eligible for coverage / N/A': None,
    '': None,
    0: 0,
    1: 1,
    '0': 0,
    '1': 1,
}

YES_NO_EXTENDED_MAPPING = {
    'Yes': 1,
    'No': 0,
    "I don't know": 0.5,
    'Maybe': 0.5,
    'I am not sure': 0.5,
    'N/A': None,
    'Not applicable to me': None,
    '': None,
}

EASE_MAPPING = {
    'Very easy': 1.0,
    'Somewhat easy': 0.75,
    'Neither easy nor difficult': 0.5,
    'Somewhat difficult': 0.25,
    'Very difficult': 0.0,
    "I don't know": 0.5,
    '': None,
}

FREQUENCY_MAPPING = {
    'Never': 0,
    'Rarely': 0.25,
    'Sometimes': 0.5,
    'Often': 0.75,
    'Always': 1.0,
    'Not applicable to me': None,
    '': None,
}

OPENNESS_MAPPING = {
    'Very open': 1.0,
    'Somewhat open': 0.75,
    'Neutral': 0.5,
    'Somewhat not open': 0.25,
    'Not open at all': 0.0,
    'Not applicable to me (I do not have a mental illness)': None,
    '': None,
}

PREVIOUS_EMPLOYERS_MAPPING = {
    'Yes, they all did': 1.0,
    'Some did': 0.5,
    'No, none did': 0.0,
    "I don't know": 0.5,
    'N/A (not currently aware)': None,
    '': None,
}

PREVIOUS_EMPLOYERS_AWARE_MAPPING = {
    'Yes, I was aware of all of them': 1.0,
    'I was aware of some': 0.5,
    'No, I only became aware later': 0.25,
    'N/A (not currently aware)': None,
    "I don't know": 0.5,
    '': None,
}

ANONYMITY_PREVIOUS_MAPPING = {
    'Yes, always': 1.0,
    'Sometimes': 0.5,
    'No': 0.0,
    "I don't know": 0.5,
    '': None,
}

PREVIOUS_COWORKERS_MAPPING = {
    'Yes, at all of my previous employers': 1.0,
    'Some of my previous employers': 0.5,
    'No, at none of my previous employers': 0.0,
    "I don't know": 0.5,
    '': None,
}

CONSEQUENCES_PREVIOUS_MAPPING = {
    'None of them': 0.0,
    'Some of them': 0.5,
    'Yes, all of them': 1.0,
    "I don't know": 0.5,
    '': None,
}

REVEAL_MAPPING = {
    "Yes, always": 1.0,
    "Sometimes, if it comes up": 0.5,
    "No, because it doesn't matter": 0.25,
    "No, because it would impact me negatively": 0.0,
    "Not applicable to me": None,
    "I'm not sure": 0.5,
    '': None,
}

IMPACT_MAPPING = {
    'Yes': 1,
    'No': 0,
    "I'm not sure": 0.5,
    'Not applicable to me': None,
    '': None,
}

CAREER_HURT_MAPPING = {
    'Yes, I think it would': 1.0,
    'Yes, it has': 1.0,
    'Maybe': 0.5,
    "No, I don't think it would": 0.0,
    'No, it has not': 0.0,
    '': None,
}

COWORKER_VIEW_MAPPING = {
    'Yes, I think they would': 1.0,
    'Yes, they do': 1.0,
    'Maybe': 0.5,
    "No, I don't think they would": 0.0,
    'No, they do not': 0.0,
    '': None,
}

PRODUCTIVITY_PERCENTAGE_MAPPING = {
    '1-25%': 0.125,
    '26-50%': 0.38,
    '51-75%': 0.63,
    '76-100%': 0.88,
    '': None,
}

COMPANY_SIZE_MAPPING = {
    '1-5': 1,
    '6-25': 2,
    '26-100': 3,
    '100-500': 4,
    '500-1000': 5,
    'More than 1000': 6,
    '': None,
}

REMOTE_WORK_MAPPING = {
    'Never': 0,
    'Sometimes': 0.5,
    'Always': 1.0,
    '': None,
}

# Number of clusters for worker profiling
N_CLUSTERS = 3

# Model parameters
TEST_SIZE = 0.2
CV_FOLDS = 5
