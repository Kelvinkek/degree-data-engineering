# Real-Time Forex Streaming and LSTM Forecasting Pipeline

A Big Data Engineering project that builds an end-to-end pipeline for **real-time forex price streaming, processing, storage, and forecasting**. Live market data for three currency pairs (EUR/USD, JPY/USD, XAU/USD — Gold) is scraped from Yahoo Finance, streamed through Apache Kafka, processed by Apache Spark Structured Streaming, persisted to MongoDB and Hive, and used to train an LSTM model for short-term price prediction.

This project was completed as part of the Big Data Engineering module during our degree.

## Architecture

```
Yahoo Finance API
        │
        ▼
┌──────────────────┐
│  Kafka Producer  │  ──── continuously fetches 1-minute candles
│   (per symbol)   │       and publishes to Kafka topics
└────────┬─────────┘
         │
         ▼
   Apache Kafka  ─── topics: XAU, EUR, JPY
         │
         ▼
┌──────────────────┐
│  Spark Streaming │  ──── consumes, parses JSON, formats numerics,
│    Consumer      │       splits date/time
└────────┬─────────┘
         │
         ├──────────► MongoDB (raw stream archive)
         │
         └──────────► Hive on HDFS (analytical warehouse)
                          │
                          ▼
                  ┌──────────────┐
                  │  LSTM Model  │  ── time-series forecasting
                  │  (Keras)     │       (PySpark + TensorFlow)
                  └──────┬───────┘
                         │
                         ▼
                  Neo4j Visualization
                  MongoDB Visualization
```

## Project Overview

The pipeline consists of six stages:

1. **Scraping (Producer)** — `yfinance` fetches 1-minute OHLCV data; Kafka producer continuously publishes new candles
2. **Streaming (Consumer)** — Spark Structured Streaming consumes Kafka topics, parses JSON, and formats columns
3. **Preprocessing** — separate scripts for historical (batch) and streaming (real-time) data preparation
4. **Storage** — raw stream goes to MongoDB; cleaned data to Hive (HDFS-backed warehouse)
5. **Modelling** — LSTM (with optional Linear Regression baseline) trained on historical data, predicts future prices and directional accuracy
6. **Visualization** — interactive dashboards backed by MongoDB and Neo4j

## Files

| File | Purpose |
|---|---|
| `Scraping.py` | Kafka producer — scrapes Yahoo Finance and publishes to Kafka |
| `Streaming.py` | Spark Structured Streaming consumer — Kafka → MongoDB |
| `preprocess_historical.py` | Batch preprocessing for historical training data |
| `preprocess_streaming.py` | Real-time preprocessing of streaming data |
| `LSTM_Modelling.py` | LSTM model training and forecasting (PySpark + Keras) |
| `Linear_Regression_Modelling.py` | Baseline regression model |
| `Linear_Regression_Modelling_CV.py` | Linear regression with cross-validation |
| `Loop.sh` | Bash orchestration script — runs the full modelling pipeline once, then loops every 30 min |
| `MonoDB_Visualisation.ipynb` | MongoDB-backed visualization notebook |
| `Neo4j_Visualisation.ipynb` | Neo4j graph visualization notebook |

## How to Run

### Prerequisites

- **Apache Kafka** (with Zookeeper) running on `localhost:9092`
- **MongoDB** running on `localhost:27017`
- **Apache Spark 3.5+** with PySpark
- **Hive Metastore** on `thrift://localhost:9083` (for the LSTM stage)
- **Neo4j** (for graph visualization, optional)
- **Python 3.10+**

### Install dependencies

```bash
pip install yfinance pandas numpy kafka-python pyspark pymongo tensorflow scikit-learn neo4j
```

### Pipeline execution order

1. **Start Kafka and MongoDB** (and Hive/Neo4j if running modelling/visualization).
2. **Run the producer** — scrapes Yahoo Finance and pushes to Kafka:
   ```bash
   python Scraping.py
   ```
3. **Run the streaming consumer** — Kafka → MongoDB:
   ```bash
   spark-submit Streaming.py
   ```
4. **Train the LSTM model** on historical data:
   ```bash
   spark-submit LSTM_Modelling.py
   ```
5. **Open the visualization notebooks**:
   ```bash
   jupyter notebook MonoDB_Visualisation.ipynb
   jupyter notebook Neo4j_Visualisation.ipynb
   ```

## Tech Stack

- **Apache Kafka** — distributed message broker for streaming ingestion
- **Apache Spark (Structured Streaming + SQL)** — distributed stream processing
- **MongoDB** — document store for raw streaming archive
- **Hive on HDFS** — analytical data warehouse
- **Neo4j** — graph database for relationship-based visualization
- **TensorFlow / Keras** — LSTM time-series model
- **scikit-learn** — Linear Regression baseline, evaluation metrics
- **yfinance** — Yahoo Finance data scraping
- **PySpark** — Python API for Spark
