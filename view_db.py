import sqlite3
import pandas as pd
import os

DB_PATH = "predictions.db"

def view_database():
    if not os.path.exists(DB_PATH):
        print(f"❌ Database file '{DB_PATH}' not found.")
        print("   Make some predictions in the app first!")
        return

    print(f"📂 Connecting to {DB_PATH}...\n")
    
    conn = sqlite3.connect(DB_PATH)
    
    # Get Table Info
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        print(f"Found Tables: {[t[0] for t in tables]}")
        
        # Dump Predictions
        print("\n📋 Content of 'predictions' table:")
        df = pd.read_sql_query("SELECT * FROM predictions", conn)
        
        if df.empty:
            print("   (Table is empty)")
        else:
            # Adjust display options
            pd.set_option('display.max_columns', None)
            pd.set_option('display.width', 1000)
            print(df)
            
            print(f"\n📊 Total Records: {len(df)}")
            print(f"   High Risk: {df[df['prediction'] == 1].shape[0]}")
            print(f"   Low Risk:  {df[df['prediction'] == 0].shape[0]}")
            
    except Exception as e:
        print(f"Error reading database: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    view_database()
