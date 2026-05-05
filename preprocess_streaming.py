from pymongo import MongoClient
import json
import pandas as pd
import numpy as np
import time
from datetime import datetime
import subprocess
from pyspark import SparkContext, SparkConf
from pyspark.sql import SparkSession

# --- Configuration ---
DATABASE_NAME = "XAU"
COLLECTION_NAME = "xau_collection"
MONGO_URI = "mongodb://localhost:27017/"

# --- MongoDB Connection ---
client = MongoClient(MONGO_URI)
db = client[DATABASE_NAME]
collection = db[COLLECTION_NAME]

# Create SparkContext
conf = SparkConf().setAppName("Preprocessing").setMaster("local[*]")  # Set master to local for testing
sc = SparkContext(conf=conf)
spark = SparkSession(sc)

def write_to_hdfs(df):
    # Write DataFrame to a temporary CSV
    temp_csv = '/tmp/temp_data.csv'
    df.to_csv(temp_csv, index=False, header=False)  # No header as Hive table expects no header
    put_command = f"hdfs dfs -put -f {temp_csv} /user/hive/warehouse/forex_data/temp_data.csv"
    subprocess.run(put_command, check=True, shell=True)
    print("File successfully written to HDFS")

def load_data_to_hive(hdfs_path, table_name):
    load_data_command = f"LOAD DATA INPATH '{hdfs_path}' INTO TABLE forex.forex_data"
    try:
        # Running the Hive command to load data
        result = subprocess.run(['hive', '-e', load_data_command], check=True, capture_output=True, text=True)
        print("Data successfully loaded into Hive")
        if result.stdout:
            print("Output:", result.stdout)
        if result.stderr:
            print("Error Output:", result.stderr)
    except subprocess.CalledProcessError as e:
        print("Failed to load data into Hive table:")
        print("Error:", e.stderr)

# Function to handle preprocessing and data extraction
def preprocess_and_extract_data():
    # Get the current date and time
    current_date_time = datetime.now()
    # Construct the datetime string
    datetime_str = f"{current_date_time.strftime('%Y-%m-%d')} {current_date_time.strftime('%H:%M:%S')}"

    # Query MongoDB and sort based on the concatenated datetime field
    latest_records = collection.find().sort([('date', -1), ('time', -1)]).limit(30)

    df = pd.DataFrame(list(latest_records))
    # Handle missing values (if any)
    df.dropna(inplace=True)
    # Remove duplicate entries based on specific columns
    duplicates = df[df.duplicated()]
    df = df.drop_duplicates()
    df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'])
    numerical_columns = ['Open', 'High', 'Low', 'Close']
    for column in numerical_columns:
        df[column] = df[column].replace(',', '', regex=True).astype('float64')
        df[column] = np.log(df[column])

    df = df[['Open', 'High', 'Low', 'Close', 'datetime']]

    # Convert Pandas DataFrame to Spark DataFrame
    spark_df = spark.createDataFrame(df)

    # Convert Spark DataFrame to RDD
    rdd = spark_df.rdd

    # Handle outliers (if any) based on z-score
    mean_close = rdd.map(lambda row: row['Close']).mean()
    std_close = rdd.map(lambda row: row['Close']).stdev()
    z_score_filter = lambda row: abs((row['Close'] - mean_close) / std_close) < 3
    filtered_rdd = rdd.filter(z_score_filter)

    # Convert RDD back to DataFrame
    filtered_df = filtered_rdd.toDF()
    filtered_df = filtered_df.toPandas()
    # filtered_df.show()
    print("Done preprocessing")

    # Define HDFS path
    hdfs_path = '/user/hive/warehouse/forex_data/temp_data.csv'
    # Write to HDFS
    write_to_hdfs(filtered_df)
    load_data_to_hive(hdfs_path, 'forex_data')

if __name__ == "__main__":
    preprocess_and_extract_data()