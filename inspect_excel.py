import pandas as pd
import os

file_path = "outputs/submission_results.xlsx"
if os.path.exists(file_path):
    try:
        df = pd.read_excel(file_path)
        print("Columns:", df.columns.tolist())
        print("First 3 rows:")
        print(df.head(3))
    except Exception as e:
        print(f"Error reading excel: {e}")
else:
    print("File not found.")
