import sqlite3
import pandas as pd
from datetime import datetime
import os

class DatabaseManager:
    def __init__(self, db_path="predictions.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialize the database table if it doesn't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                age INTEGER,
                gender TEXT,
                family_history INTEGER,
                prediction INTEGER,
                probability REAL,
                risk_level TEXT
            )
        ''')
        
        conn.commit()
        conn.close()

    def save_prediction(self, input_data: dict, prediction: int, probability: float):
        """Save a user prediction to the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Extract basic info if available, else default
        age = input_data.get('What is your age?', 0)
        # Gender might not be in the form, so we skip or default
        gender = "N/A" 
        family_history = input_data.get('Do you have a family history of mental illness?', 0)
        
        risk_level = "High" if prediction == 1 else "Low"
        
        cursor.execute('''
            INSERT INTO predictions (timestamp, age, gender, family_history, prediction, probability, risk_level)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (datetime.now(), age, gender, family_history, int(prediction), float(probability), risk_level))
        
        conn.commit()
        conn.close()

    def get_stats(self):
        """Get aggregate statistics"""
        conn = sqlite3.connect(self.db_path)
        
        # Total count
        total_cursor = conn.execute("SELECT COUNT(*) FROM predictions")
        total_count = total_cursor.fetchone()[0]
        
        if total_count == 0:
            conn.close()
            return {"total": 0, "high_risk_pct": 0, "avg_prob": 0}
        
        # High risk count
        risk_cursor = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 1")
        high_risk_count = risk_cursor.fetchone()[0]
        
        # Avg probability
        prob_cursor = conn.execute("SELECT AVG(probability) FROM predictions")
        avg_prob = prob_cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "total": total_count,
            "high_risk_pct": (high_risk_count / total_count) * 100,
            "avg_prob": avg_prob * 100
        }

    def get_recent_predictions(self, limit=5):
        """Get recent raw predictions"""
        conn = sqlite3.connect(self.db_path)
        query = "SELECT timestamp, age, gender, family_history, risk_level, probability FROM predictions ORDER BY timestamp DESC LIMIT ?"
        df = pd.read_sql_query(query, conn, params=(limit,))
        conn.close()
        return df

    def fetch_all_records(self):
        """Fetch all records for admin view"""
        conn = sqlite3.connect(self.db_path)
        query = "SELECT * FROM predictions ORDER BY timestamp DESC"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
