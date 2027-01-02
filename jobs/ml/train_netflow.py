"""Rôle    : modèle 1, flux net (arrivées - départs) par station et par heure (T23, EF-M1 à M4).
Entrées : /bikeflow/silver/{trips,stations,weather}
Sorties : /bikeflow/models/netflow (meilleur modèle), tables model_metrics et net_flow_forecast
Validation temporelle : apprentissage 2024-01 à 2026-06, test 2026-07 à 2026-11.
La grille station x jour x heure (heures sans trajet = 0) est échantillonnée pour tenir en mémoire.
Lancement : comme batch_to_cassandra.py ; numpy doit être installé sur spark-master.
"""
import os

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import SparkSession, functions as F

BASE = os.getenv("BIKEFLOW_BASE", "hdfs://namenode:8020/bikeflow")
DRY_RUN = os.getenv("DRY_RUN")
TRAIN_FRACTION = float(os.getenv("TRAIN_FRACTION", "0.04"))
TEST_FRACTION = float(os.getenv("TEST_FRACTION", "0.10"))
SPLIT, END = "2026-07-01", "2026-12-01"
FEATURES = ["hour", "weekday", "month", "is_holiday", "capacity", "lat", "lon",
            "hist_flow", "temperature_2m", "precipitation"]
HOLIDAYS = [f"{year}-{day}" for year, days in {
    2024: "01-01 01-15 02-19 05-27 06-19 07-04 09-02 10-14 11-11 11-28 12-25",
    2025: "01-01 01-20 02-17 05-26 06-19 07-04 09-01 10-13 11-11 11-27 12-25",
    2026: "01-01 01-19 02-16 05-25 06-19 07-03 09-07 10-12 11-11 11-26 12-25",
}.items() for day in days.split()]


def cassandra(df, table):
    if not DRY_RUN:
        df.write.format("org.apache.spark.sql.cassandra") \
            .options(keyspace="bikeflow", table=table).mode("append").save()


def main():
    spark = (SparkSession.builder.appName("train_netflow")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", 96).getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    trips = spark.read.parquet(f"{BASE}/silver/trips").select(
        "start_station_id", "end_station_id", "started_at", "ended_at")
    events = trips.select(F.col("start_station_id").alias("short_name"),
                          F.col("started_at").alias("t"), F.lit(-1).alias("v")) \
        .unionByName(trips.select(F.col("end_station_id").alias("short_name"),
                                  F.col("ended_at").alias("t"), F.lit(1).alias("v"))) \
        .filter(f"short_name IS NOT NULL AND t >= '2024-01-01' AND t < '{END}'")
    flows = events.groupBy("short_name", F.to_date("t").alias("date"), F.hour("t").alias("hour")) \
        .agg(F.sum("v").alias("net_flow")).persist()

    stations = spark.read.parquet(f"{BASE}/silver/stations") \
        .select("short_name", "station_id", "capacity", "lat", "lon").dropna()
    # Jours avec au moins un trajet (le 23/02/2026, service coupé, est donc exclu)
    calendar = flows.select("date").distinct()
    active = flows.groupBy("short_name").agg(F.min("date").alias("first"), F.max("date").alias("last"))
    station_days = (active.join(stations, "short_name")
                    .join(F.broadcast(calendar), F.col("date").between(F.col("first"), F.col("last")))
                    .withColumn("weekday", F.dayofweek("date")))

    # Flux habituel calculé sur la seule période d'apprentissage : pas d'information venue du test
    n_days = station_days.filter(F.col("date") < SPLIT).groupBy("short_name", "weekday").count()
    hist = (flows.filter(F.col("date") < SPLIT).withColumn("weekday", F.dayofweek("date"))
            .groupBy("short_name", "weekday", "hour").agg(F.sum("net_flow").alias("total"))
            .join(n_days, ["short_name", "weekday"])
            .select("short_name", "weekday", "hour", (F.col("total") / F.col("count")).alias("hist_flow")))

    weather = spark.read.parquet(f"{BASE}/silver/weather").select(
        F.to_date("time").alias("date"), F.hour("time").alias("hour"), "temperature_2m", "precipitation")
    hours = spark.range(24).select(F.col("id").cast("int").alias("hour"))
    grid = station_days.crossJoin(F.broadcast(hours))

    def dataset(rows):
        return (rows.join(flows, ["short_name", "date", "hour"], "left")
                .join(hist, ["short_name", "weekday", "hour"], "left")
                .join(F.broadcast(weather), ["date", "hour"])
                .fillna(0, ["net_flow", "hist_flow"])
                .withColumn("month", F.month("date"))
                .withColumn("is_holiday", F.date_format("date", "yyyy-MM-dd").isin(HOLIDAYS).cast("int")))

    train = dataset(grid.filter(F.col("date") < SPLIT).sample(TRAIN_FRACTION, seed=42)).persist()
    test = dataset(grid.filter(F.col("date") >= SPLIT).sample(TEST_FRACTION, seed=42)).persist()
    print(f"BILAN lignes apprentissage={train.count()} test={test.count()}", flush=True)

    def evaluate(predictions, column):
        return {m: RegressionEvaluator(labelCol="net_flow", predictionCol=column, metricName=m)
                .evaluate(predictions) for m in ("mae", "rmse", "r2")}

    results = {"moyenne_historique": evaluate(test, "hist_flow")}
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    models = {}
    for name, algorithm in [
            ("LinearRegression", LinearRegression(labelCol="net_flow")),
            ("GBT", GBTRegressor(labelCol="net_flow", maxIter=30, maxDepth=6, seed=42))]:
        models[name] = Pipeline(stages=[assembler, algorithm]).fit(train)
        results[name] = evaluate(models[name].transform(test), "prediction")
    for name, values in results.items():
        print(f"BILAN {name} : " + " ".join(f"{k}={v:.4f}" for k, v in values.items()), flush=True)

    best = min(models, key=lambda n: results[n]["mae"])
    models[best].write().overwrite().save(f"{BASE}/models/netflow")
    cassandra(spark.createDataFrame(
        [("flux_net", a, m, float(v)) for a, vals in results.items() for m, v in vals.items()],
        "model STRING, algorithm STRING, metric STRING, value DOUBLE"), "model_metrics")

    # Prévisions de la dernière semaine du test, identifiées par l'UUID
    week = dataset(grid.filter(F.col("date") >= "2026-11-24"))
    forecast = models[best].transform(week).select(
        "station_id", F.col("date").alias("day"), "hour", F.col("prediction").alias("net_flow"))
    cassandra(forecast, "net_flow_forecast")
    print(f"BILAN meilleur modèle={best}, prévisions={forecast.count()}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
