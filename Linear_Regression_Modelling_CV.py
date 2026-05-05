from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql.functions import col, abs
import numpy as np
import pandas as pd

def initialize_spark_session():
    return SparkSession.builder \
        .appName("Linear Regression Forex Prediction") \
        .config("spark.sql.warehouse.dir", "hdfs:///user/hive/warehouse") \
        .config("hive.metastore.uris", "thrift://localhost:9083") \
        .enableHiveSupport() \
        .getOrCreate()

def load_forex_data(spark_session):
    spark_session.sql("USE forex")
    return spark_session.sql("SELECT datetime, Close, Open, High, Low FROM forex_data")

def prepare_data_for_ml(data_frame):
    vector_assembler = VectorAssembler(inputCols=["Open", "High", "Low"], outputCol="features")
    v_df = vector_assembler.transform(data_frame)
    return v_df.select(["datetime", "features", "Close"])

def split_data(data_frame):
    return data_frame.randomSplit([0.8, 0.2], seed=42)

def train_linear_regression_model(train_data):
    lr = LinearRegression(featuresCol='features', labelCol='Close')
    paramGrid = ParamGridBuilder() \
        .addGrid(lr.regParam, [0.01, 0.1, 1.0]) \
        .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0]) \
        .build()
    crossval = CrossValidator(estimator=lr,
                              estimatorParamMaps=paramGrid,
                              evaluator=RegressionEvaluator(labelCol="Close", predictionCol="prediction", metricName="r2"),
                              numFolds=5,
                              seed=42)  # Ensure consistent seed for reproducibility
    lr_model = crossval.fit(train_data)
    return lr_model

def evaluate_model(predictions):
    evaluator = RegressionEvaluator(labelCol="Close", predictionCol="prediction")
    rmse = evaluator.evaluate(predictions, {evaluator.metricName: "rmse"})
    mse = evaluator.evaluate(predictions, {evaluator.metricName: "mse"})
    r2 = evaluator.evaluate(predictions, {evaluator.metricName: "r2"})
    print(f"Root Mean Squared Error (RMSE): {rmse}")
    print(f"Mean Squared Error (MSE): {mse}")
    print(f"R-squared: {r2}")


    tolerance = 0.05
    accurate_predictions = predictions.withColumn('is_accurate',
                                                  (abs(col('prediction') - col('Close')) / col('Close') <= tolerance).cast('int'))
    accuracy = accurate_predictions.select('is_accurate').groupBy().avg().first()[0] * 100
    print(f"Custom Accuracy (within 5% tolerance): {accuracy:.2f}%")

def export_data_to_neo4j(train_df, predictions):
    train_pd = train_df.toPandas()
    test_pd = predictions.toPandas()

    column_1 = np.concatenate([train_pd['Close'], test_pd['Close']])
    column_2 = np.concatenate([train_pd['Close'], test_pd['prediction']])

    neo4j_data = pd.DataFrame({
        'datetime': np.concatenate([train_pd['datetime'], test_pd['datetime']]),
        'Actual': column_1,
        'Predicted': column_2
    })

    neo4j_data.to_csv('linear_regression.csv', index=False)

def run_forex_prediction_model():
    spark = initialize_spark_session()
    forex_data = load_forex_data(spark)
    prepared_data = prepare_data_for_ml(forex_data)
    train_data, test_data = split_data(prepared_data)
    lr_model = train_linear_regression_model(train_data)
    predictions = lr_model.transform(test_data)
    evaluate_model(predictions)
    export_data_to_neo4j(train_data, predictions)
    spark.stop()

# Run the model
run_forex_prediction_model()