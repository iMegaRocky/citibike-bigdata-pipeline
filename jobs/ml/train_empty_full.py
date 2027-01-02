"""Rôle    : modèle 2, station vide, pleine ou normale dans 30 minutes (T24, EF-M6 à M8).
Entrées : /bikeflow/bronze/gbfs_json (snapshots du collecteur), /bikeflow/silver/stations,
          Cassandra station_hourly_profile. Variables construites avec les fonctions de T22.
Sorties : /bikeflow/silver/snapshots_features_local, /bikeflow/models/empty_full, model_metrics.
Découpage par date : les 20 derniers % de la période servent au test.
La météo n'est pas encore utilisée (l'historique ingéré s'arrête au 30/11/2026).
Lancement : comme train_netflow.py (connecteur Cassandra et numpy).
"""
import os
import sys
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streaming"))
from build_snapshot_dataset import enrich, examples  # noqa: E402
from stream_status import indicators  # noqa: E402

BASE = os.getenv("BIKEFLOW_BASE", "hdfs://namenode:8020/bikeflow")
DRY_RUN = os.getenv("DRY_RUN")
MAX_TRAIN = int(os.getenv("MAX_TRAIN", "1000000"))
CLASSES = ["normal", "vide", "pleine"]
FEATURES = ["bikes", "ebikes", "docks", "fill_ratio", "delta_10", "delta_20", "delta_30",
            "hour", "weekday", "capacity", "avg_net_flow"]
SCHEMA = """last_updated LONG, data STRUCT<stations: ARRAY<STRUCT<station_id: STRING,
num_bikes_available: INT, num_ebikes_available: INT, num_docks_available: INT, is_installed: INT>>>"""


def cassandra(spark_or_df, table):
    source = spark_or_df.read if isinstance(spark_or_df, SparkSession) else spark_or_df.write
    return source.format("org.apache.spark.sql.cassandra").options(keyspace="bikeflow", table=table)


def build(spark):
    status = (spark.read.schema(SCHEMA).option("recursiveFileLookup", True)
              .json(f"{BASE}/bronze/gbfs_json")
              .select("last_updated", F.explode("data.stations").alias("s"))
              .select("last_updated", "s.*")
              .dropDuplicates(["station_id", "last_updated"]))
    info = spark.read.parquet(f"{BASE}/silver/stations")
    profile = (spark.read.parquet(os.getenv("PROFILE_PATH")) if DRY_RUN
               else cassandra(spark, "station_hourly_profile").load())
    path = f"{BASE}/silver/snapshots_features_local"
    enrich(examples(indicators(status)), info, profile).write.mode("overwrite").parquet(path)
    return spark.read.parquet(path).fillna(0, ["capacity", "avg_net_flow"])  # station sans profil : 0


def scores(df, predicted):
    """Précision, rappel et F1 des classes vide et pleine."""
    out = {}
    for name in CLASSES[1:]:
        tp, fp, fn = df.select(
            F.sum(((F.col(predicted) == name) & (F.col("label") == name)).cast("int")),
            F.sum(((F.col(predicted) == name) & (F.col("label") != name)).cast("int")),
            F.sum(((F.col(predicted) != name) & (F.col("label") == name)).cast("int"))).first()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.update({f"precision_{name}": precision, f"rappel_{name}": recall, f"f1_{name}": f1})
    return out


def main():
    spark = (SparkSession.builder.appName("train_empty_full")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", 96).getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    data = build(spark)
    stamp = F.col("ts").cast("long")
    total, first, last, minutes = data.select(
        F.count("*"), F.min(stamp), F.max(stamp), F.countDistinct("ts")).first()
    if not total:
        sys.exit("Aucun exemple : pas assez de snapshots consécutifs.")
    # Découpage au 80e percentile du temps réellement collecté (les coupures ne comptent pas)
    cut = data.select(F.percentile_approx(stamp, 0.8)).first()[0]
    print(f"BILAN exemples={total} minutes={minutes} soit {minutes / 1440:.2f} jours, "
          f"test à partir de {cut} (UTC, secondes)", flush=True)

    # 30 minutes d'écart entre les deux : la cible d'un exemple d'apprentissage reste avant le test
    train_all = data.filter(stamp < cut - 1800)
    test_all = data.filter(stamp >= cut)
    train = train_all.sample(min(1.0, MAX_TRAIN / max(train_all.count(), 1)), seed=42)
    test = test_all.sample(min(1.0, MAX_TRAIN / max(test_all.count(), 1)), seed=42).persist()

    counts = {r["label"]: r["count"] for r in train.groupBy("label").count().collect()}
    n = sum(counts.values())
    weight = F.lit(1.0)
    for name in CLASSES:  # racine carrée : favorise le rappel sans noyer la précision
        if counts.get(name):
            weight = F.when(F.col("label") == name, (n / (3 * counts[name])) ** 0.5).otherwise(weight)
    index = F.when(F.col("label") == "vide", 1.0).when(F.col("label") == "pleine", 2.0).otherwise(0.0)
    train = train.withColumn("y", index).withColumn("weight", weight).persist()
    print(f"BILAN classes apprentissage={counts}", flush=True)

    model = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURES, outputCol="features"),
        RandomForestClassifier(labelCol="y", weightCol="weight", numTrees=40, maxDepth=10, seed=42),
    ]).fit(train)

    names = F.array(*[F.lit(c) for c in CLASSES])
    predicted = (model.transform(test)
                 .withColumn("y", index)
                 .withColumn("model_class", names[F.col("prediction").cast("int")])
                 .withColumn("p", vector_to_array("probability")).persist())
    results = {"persistance": scores(predicted, "state"),
               "RandomForest": scores(predicted, "model_class")}
    for i, name in [(1, "vide"), (2, "pleine")]:
        binary = predicted.select(F.col("p")[i].alias("score"), (F.col("y") == i).cast("double").alias("t"))
        results["RandomForest"][f"pr_auc_{name}"] = BinaryClassificationEvaluator(
            rawPredictionCol="score", labelCol="t", metricName="areaUnderPR").evaluate(binary)
    for algorithm, values in results.items():
        print(f"BILAN {algorithm} : " + " ".join(f"{k}={v:.3f}" for k, v in values.items()), flush=True)
    print("Matrice de confusion (lignes : réel, colonnes : prédit)")
    predicted.crosstab("label", "model_class").show()

    model.write().overwrite().save(f"{BASE}/models/empty_full")
    if not DRY_RUN:
        rows = [("vide_pleine", a, m, float(v)) for a, d in results.items() for m, v in d.items()]
        cassandra(spark.createDataFrame(rows, "model STRING, algorithm STRING, metric STRING, value DOUBLE"),
                  "model_metrics").mode("append").save()
    spark.stop()


if __name__ == "__main__":
    main()
