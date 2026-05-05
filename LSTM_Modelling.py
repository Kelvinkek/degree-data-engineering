from pyspark.sql import SparkSession
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import time

# Initialize Spark Session
def init_spark_session():
    spark = SparkSession.builder \
        .appName("LSTM Gold Prediction") \
        .config("spark.sql.warehouse.dir", "hdfs:///user/hive/warehouse") \
        .config("hive.metastore.uris", "thrift://localhost:9083") \
        .enableHiveSupport() \
        .getOrCreate()
    spark.sql("USE forex")
    return spark

# Load and prepare data
def load_data(spark):
    df = spark.sql("SELECT * FROM forex_data")
    df.show()  # Display some of the data
    return df.toPandas()

def create_dataset(data, time_step=1):
    X, y = [], []
    if len(data) > time_step:  # Check if there's enough data
        for i in range(len(data) - time_step - 1):
            a = data[i:(i + time_step), 0]  # Extract the sequence from data
            X.append(a)
            y.append(data[i + time_step, 0])
        X, y = np.array(X), np.array(y)
        X = X.reshape((X.shape[0], X.shape[1], 1))  # Reshape for LSTM [samples, time steps, features]
        return X.astype(np.float32), y.astype(np.float32)
    else:
        print("Not enough data to create dataset. Increase your dataset size or decrease the time_step.")
        return np.array([]), np.array([])  # Return empty arrays if not enough data


def build_model(time_step):
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(time_step, 1)),
        LSTM(50),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# Train the model
def train_model(X_train, y_train, time_step, epochs=20, batch_size=32):
    model = build_model(time_step)
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1)
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test).flatten()
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    accuracy = calculate_accuracy(y_test, y_pred)
    print(f"Mean Squared Error: {mse}")
    print(f"R-squared: {r2}")
    print(f"Accuracy Score: {accuracy}")
    return y_pred

# Function to calculate directional accuracy
def calculate_accuracy(y_true, y_pred):
    y_true_direction = np.sign(np.diff(y_true))
    y_pred_direction = np.sign(np.diff(y_pred))

    # Align array lengths
    min_len = min(len(y_true_direction), len(y_pred_direction))
    y_true_direction = y_true_direction[:min_len]
    y_pred_direction = y_pred_direction[:min_len]

    correct_predictions = np.sum(y_true_direction == y_pred_direction)
    total_predictions = len(y_true_direction)
    return correct_predictions / total_predictions

# Function to predict future values
def predict_future_values(model, last_sequence, future_steps=30):
    current_sequence = last_sequence
    future_predictions = []
    for _ in range(future_steps):
        next_value = model.predict(current_sequence[np.newaxis, :, :]).flatten()
        future_predictions.append(next_value[0])
        # Update the current sequence to include the predicted value
        current_sequence = np.roll(current_sequence, -1)
        current_sequence[-1] = next_value
    return future_predictions

# Train and evaluate the LSTM model
def train_evaluate_model(model, X_train, y_train):
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

    # Predict on the entire dataset
    y_pred = model.predict(X_train).flatten()

    # Evaluate performance metrics
    mse = mean_squared_error(y_train, y_pred)
    r2 = r2_score(y_train, y_pred)
    accuracy = calculate_accuracy(y_train, y_pred)
    return mse, r2, accuracy, y_train, y_pred

def create_neo4j_dataframe(df_pd, y_train, y_test, y_pred, future_values):
    # Calculate split indices for 80-20 splits
    split_index_train = int(len(y_train) * 0.8)
    split_index_future = int(len(future_values) * 0.2)

    # Actual column: 80% training data + 20% testing data
    actual = np.concatenate([y_train[:split_index_train], y_test[:split_index_train]])

    # Predict column: 80% training data + 20% future_values
    predict = np.concatenate([y_train[:split_index_train], future_values[:split_index_future]])

    # Assuming you have a way to generate future datetime values
    future_dates = pd.date_range(start=df_pd['datetime'].iloc[-1], periods=len(future_values) + 1, freq='D')[1:]
    extended_dates = pd.concat([df_pd['datetime'], pd.Series(future_dates)])

    # Pad the actual and predict arrays to match the length of future_values
    actual_padded = np.pad(actual, (0, max(0, len(future_values) - len(actual))), constant_values=np.nan)
    predict_padded = np.pad(predict, (0, max(0, len(future_values) - len(predict))), constant_values=np.nan)

    # Ensure that datetime, actual, and predict have manageable lengths
    min_length = min(len(extended_dates), len(actual_padded), len(predict_padded))

    # Create the DataFrame without 'Future Predict' column
    neo4j_data = pd.DataFrame({
        'datetime': extended_dates[:min_length],
        'Actual': actual_padded[:min_length],
        'Predict': predict_padded[:min_length]
    })
    return neo4j_data

def create_neo4j_dataframe_2(df_pd, future_values):
    # Future Predict column: 100% of future_values
    future_predict = future_values  # Directly use the array of future values

    # Assuming you have a way to generate future datetime values
    future_dates = pd.date_range(start=df_pd['datetime'].iloc[-1], periods=len(future_values) + 1, freq='D')[1:]
    extended_dates = pd.concat([df_pd['datetime'], pd.Series(future_dates)])

    # Pad the future_predict array to match the length of extended_dates
    future_predict_padded = np.pad(future_predict, (0, max(0, len(extended_dates) - len(future_predict))), constant_values=np.nan)

    # Ensure that datetime and future_predict_padded have manageable lengths
    min_length = min(len(extended_dates), len(future_predict_padded))

    # Create the DataFrame
    neo4j_data_2 = pd.DataFrame({
        'datetime': extended_dates[:min_length],
        'Future Predict': future_predict_padded[:min_length]
    })
    return neo4j_data_2

def main():
    spark = init_spark_session()
    df_pd = load_data(spark)
    X, y = create_dataset(df_pd.values, time_step=5)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = train_model(X_train, y_train, time_step=5)
#    y_pred = evaluate_model(model, X_test, y_test)

    mse, r2, accuracy, y_train, y_pred = train_evaluate_model(model, X_train, y_train)
    print(f"Mean Squared Error: {mse}")
    print(f"R-squared: {r2}")
    print(f"Accuracy Score: {accuracy}")

    # Predict future values
    last_sequence = X[-1]  # Take the last sequence for prediction
    future_values = predict_future_values(model, last_sequence, future_steps=30)

    # Prepare the DataFrame for Neo4j
    neo4j_data = create_neo4j_dataframe(df_pd, y_train, y_test, y_pred, future_values)
    print(neo4j_data.head())
    neo4j_data.to_csv('neo4j_data.csv', index=False)

    neo4j_data = create_neo4j_dataframe_2(df_pd, future_values)
    print(neo4j_data.head())
    neo4j_data.to_csv('neo4j_data_2.csv', index=False)

    spark.stop()



if __name__ == "__main__":
    main()