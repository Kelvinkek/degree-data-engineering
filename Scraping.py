import yfinance as yf
import pandas as pd
import time
from kafka import KafkaProducer
import os
import json

# Produce messages to Kafka topic
producer = KafkaProducer(bootstrap_servers=['localhost:9092'],
                         value_serializer=lambda x: json.dumps(x).encode('utf-8'))

def fetch_and_append_data(symbol):
    # Fetch data for the latest 1-minute timeframe
    data = yf.download(
        tickers=symbol,
        period="5d",
        interval="1m",
    )

    print(data.info())

    # Convert index to datetime and set timezone to UTC
    data.index = pd.to_datetime(data.index, utc=True)

    # Convert timezone to Malaysia timezone (UTC+8)
    data.index = data.index.tz_convert('Asia/Kuala_Lumpur')

    data['timestamp'] = data.index.strftime('%Y-%m-%d %H:%M:%S')

    # Iterate over each row in the DataFrame except for the latest one
    for _, row in data.iloc[:-1].iterrows():
    # Convert the row to a dictionary
        data_point = row.to_dict()

        # Send the data point to Kafka
        producer.send('XAU', data_point)

    time.sleep(60)

# Function for continuous scraping and appending only the latest data point>def continuous_scraping_to_csv(symbol):
    while True:
        # Fetch data for the latest 1-minute timeframe
        data = yf.download(
            tickers=symbol,
            period="1d",  # Fetch data for the last day
            interval="1m"  # 1-minute interval
        )

        # Convert index to datetime and set timezone to UTC
        data.index = pd.to_datetime(data.index, utc=True)

        # Convert timezone to Malaysia (UTC+8)
        data.index = data.index.tz_convert('Asia/Kuala_Lumpur')

        # Format index to include timezone
        data['timestamp'] = data.index.strftime('%Y-%m-%d %H:%M:%S')

        # Extract the latest data point without column names
        latest_data_point = data.iloc[-2].to_dict()  # Convert to dictionary

        producer.send('XAU', latest_data_point)
        producer.flush()
        time.sleep(60)  # Sleep for 60 seconds before next iteration

# Example usage:
symbol = "GC=F"

fetch_and_append_data(symbol)
continuous_scraping_to_csv(symbol)