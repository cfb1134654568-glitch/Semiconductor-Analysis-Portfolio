
import pandas as pd
import os

def inspect_sensor():
    file_path = r'C:\Users\14180\Semiconductor yield prediction and root cause analysis platform\secom\secom_cleaned.csv'
    sensor_name = 'sensor_95'

    print(f"Inspecting {sensor_name} in {file_path}\n")
    
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return

    if sensor_name in df.columns:
        print(f"--- Statistics for {sensor_name} ---")
        # Format the describe output to be more readable for small numbers
        print(df[sensor_name].describe().apply("{:.6f}".format))
        
        print(f"\n--- Value Counts for {sensor_name} ---")
        # Show top 10 most frequent values
        print(df[sensor_name].value_counts().head(10))
    else:
        print(f"Error: {sensor_name} column not found in the cleaned data.")

if __name__ == "__main__":
    inspect_sensor()

