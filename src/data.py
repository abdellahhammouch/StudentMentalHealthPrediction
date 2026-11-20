import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import LABELS, TARGET

FEATURES = [
    'Age', 'Year_of_Study', 'Sleep_Hours', 'Study_Hours_Per_Week', 'GPA',
    'Social_Media_Hours', 'Screen_Time_Hours', 'Financial_Stress',
    'Family_Support', 'Attendance_Rate', 'Physical_Activity', 'Diet_Quality',
    'Part_Time_Job', 'Previous_Mental_Health_History', 'Gender',
]


def check_data(df):
    """Validate the raw student table before creating a train/test split."""
    required = {'Student_ID', TARGET, *FEATURES}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    if df.empty:
        raise ValueError('The input dataset is empty')
    if df[TARGET].isna().any():
        raise ValueError(f'{TARGET} contains missing values')
    unexpected = sorted(set(df[TARGET].dropna().unique()).difference(LABELS))
    if unexpected:
        raise ValueError(f'Unexpected {TARGET} labels: {unexpected}')


def load_split(path):
    """Loads the CSV and returns the stratified 80/20 split."""
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET, 'Student_ID'])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
