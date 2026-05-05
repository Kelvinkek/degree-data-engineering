from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *

# Initialize SparkSession
spark = (SparkSession.builder \
    .appName("XAUUSD") \
    .master("local[*]") \
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:3.5.1")
    .getOrCreate() )

# Define schema for the incoming JSON data
schema = StructType([
    StructField("Open", FloatType(), True),
    StructField("High", FloatType(), True),
    StructField("Low", FloatType(), True),
    StructField("Close", FloatType(), True),
    StructField("Adj Close", FloatType(), True),
    StructField("Volume", IntegerType(), True),
    StructField("timestamp", StringType(), True)
])

# Define Kafka source
kafka_df = ( spark \
    .readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "XAU") \
    .load() )

kafka_df.selectExpr("CAST(key AS STRING)", "CAST(value AS STRING)")

# Convert binary to string key and value
kafka = (kafka_df
    .withColumn("key", kafka_df["key"].cast(StringType()))
    .withColumn("value", kafka_df["value"].cast(StringType())))

# Create dataframe setting schema for event data
df = kafka.withColumn("value",from_json("value",schema))

# Select the columns from the parsed DataFrame
df = df.select(col("value.*"))

# Format the Open column to have 4 decimal points
df = df.withColumn("Open", format_number("Open", 2))
df = df.withColumn("High", format_number("High", 2))
df = df.withColumn("Low", format_number("Low", 2))
df = df.withColumn("Close", format_number("Close", 2))
df = df.withColumn("Adj Close", format_number("Adj Close", 2))

# Split timestamp into date and time columns
df = df.withColumn("date", split(col("timestamp"), " ")[0])
df = df.withColumn("time", split(col("timestamp"), " ")[1])

# Remove the original timestamp column
df = df.drop("timestamp")

# --- MongoDB ---
# install the needed library
from pymongo import MongoClient
import json
import pymongo

# --- Configuration ---
DATABASE_NAME = "XAU"
COLLECTION_NAME = "xau_collection"
MONGO_URI = "mongodb://localhost:27017/"
TIMEOUT = 10

# --- MongoDB Connection ---
try:
    print("Connecting to MongoDB ... ")
    client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=TIMEOUT * 1000)
    db = client[DATABASE_NAME]
    collection = db[COLLECTION_NAME]
    client.admin.command('ismaster')
    print("Connected to MongoDB successfully!")

except ConnectionFailure:
    print(f"Connection to MongoDB timed out after {TIMEOUT} seconds.")


def save_to_mongodb(batch_df, batch_id):
    data_list = batch_df.toJSON().collect()
    print("here",data_list,"here",batch_id)

    documents = [json.loads(data) for data in data_list]

    if documents:
       collection.insert_many(documents)
       print("DONE HERE________")

# Write the data to MongoDB
query = ( df \
    .writeStream \
    .outputMode("append") \
    .foreachBatch(save_to_mongodb)
    .start() )

query.awaitTermination()