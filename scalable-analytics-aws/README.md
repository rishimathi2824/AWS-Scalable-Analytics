# Scalable & Cloud Analytics

A summary of **distributed data processing and cloud machine learning** topics I
worked through in graduate coursework — Apache Spark (PySpark) on HDFS, batch jobs on
**AWS EMR**, and model training, deployment, and tuning on **Amazon SageMaker**.

> **Coursework exposure.** This developed through a graduate course (UC San Diego,
> MGTA 466 — Scalable Analytics), working through guided assignments. Out of respect
> for academic-integrity policies, the course notebooks and solutions are **not
> published**. This page summarizes the workflows and tools I gained experience with;
> the diagrams and code snippets below are original, written here purely to illustrate
> the concepts — not the submitted coursework.

---

## Topics covered

**Distributed processing with PySpark**
Working with Spark to read and write data to/from **HDFS** and perform DataFrame
transformations and aggregations on large datasets — the foundation for processing
data that doesn't fit on a single machine.

**Distributed word count (MapReduce pattern)**
The canonical big-data exercise — tokenizing and counting across a partitioned
text corpus — illustrating how map/shuffle/reduce parallelism works
under the hood in Spark.

**Large-scale EDA on airline data**
Exploratory analysis on a large airline dataset using PySpark — grouped
aggregations and distributions computed at scale.

**Batch processing on AWS EMR**
Running Spark workloads on a managed **EMR** cluster on AWS — a 1M-record review
word-count job against data in **S3** — covering the cluster-provisioning and
job-submission workflow.

**Cloud ML on Amazon SageMaker**
The end-to-end SageMaker workflow for an **XGBoost** regression task: preprocessing
and staging data in S3, launching managed training jobs, deploying a **real-time
inference endpoint**, scoring test data, evaluating with RMSE, and running
**hyperparameter tuning**.

---

## The SageMaker ML workflow

```mermaid
flowchart LR
    A[Raw data] --> B[Preprocess in notebook]
    B --> C[(Stage in S3)]
    C --> D[SageMaker training job<br/>XGBoost]
    D --> E[Deploy real-time endpoint]
    E --> F[Score test data]
    F --> G[Evaluate RMSE]
    D --> H[Hyperparameter tuning]
    H --> E
```

## The Spark / EMR data flow

```mermaid
flowchart LR
    A[(Data in S3 / HDFS)] --> B[Spark DataFrame]
    B --> C[Transform & aggregate<br/>map / shuffle / reduce]
    C --> D[Results back to S3 / HDFS]
    D --> E[Analysis & visualization]
```

---

## Illustrative patterns

*Generic examples written for this writeup to show the shape of the work — not the
graded assignment code.*

**PySpark — read, transform, write**
```python
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("demo").getOrCreate()

df = spark.read.parquet("hdfs:///data/airline/")          # read at scale
busy = (df.groupBy("origin")
          .agg(F.count("*").alias("flights"))
          .orderBy(F.desc("flights")))
busy.write.mode("overwrite").parquet("hdfs:///out/busy/")  # write back
```

**Word count (the MapReduce pattern in Spark)**
```python
counts = (spark.read.text("s3://bucket/reviews/")
              .select(F.explode(F.split(F.col("value"), r"\s+")).alias("word"))
              .groupBy("word").count()
              .orderBy(F.desc("count")))
```

**SageMaker — train and deploy XGBoost**
```python
from sagemaker.estimator import Estimator

xgb = Estimator(image_uri=xgb_image, role=role,
                instance_count=1, instance_type="ml.m5.large",
                sagemaker_session=sess)
xgb.set_hyperparameters(objective="reg:squarederror", num_round=150)
xgb.fit({"train": train_s3, "validation": val_s3})

predictor = xgb.deploy(initial_instance_count=1, instance_type="ml.m5.large")
# ... score test data through the live endpoint, then:
predictor.delete_endpoint()   # always tear down to avoid charges
```

---

## Tools

PySpark · Apache Spark · HDFS · AWS EMR · Amazon S3 · Amazon SageMaker · XGBoost ·
Python · pandas
