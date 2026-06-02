# Scalable Clustering using the Bradley-Fayyad-Reina (BFR) Algorithm

A scalable clustering system built using the Bradley-Fayyad-Reina (BFR) algorithm, Apache Spark, and K-Means.

The project performs large-scale clustering on high-dimensional datasets by incrementally processing data in chunks while maintaining compact statistical summaries. This approach significantly reduces memory requirements while preserving clustering quality.

---

## Features

* Bradley-Fayyad-Reina (BFR) clustering
* Incremental clustering on large datasets
* Mahalanobis distance based assignment
* K-Means initialization and refinement
* Outlier detection
* Apache Spark data processing
* Compression Set (CS), Discard Set (DS), and Retained Set (RS) management
* High-dimensional clustering support

---

## Project Structure

```text
.
├── task.py
├── data/
│   └── clustering_data.txt
└── README.md
```

---

## Dataset

The algorithm expects a numerical clustering dataset in the following format:

```text
point_id,true_cluster,feature_1,feature_2,...,feature_n
```

Where:

- `point_id` = unique identifier for each data point
- `true_cluster` = ground-truth cluster label (used only for evaluation)
- `feature_1 ... feature_n` = numerical features describing the data point

Example:

```text
0,8,-127.64433989643463,-112.93438512156577,-123.4960457961025,114.4630547261514,121.64570029890073,-119.54171797733461,109.9719289517553,134.23436237925256,-117.61527240771153,120.42207629196271

1,4,-38.191305707322314,-36.739481055180704,-34.47221450208468,33.640148757948026,-53.27570482090691,59.21790911677368,53.15109003438039,36.75210113936672,28.951427009179213,41.41404989722435

2,0,194.1751258951049,-214.78572302878496,-199.46759003279055,195.93731866970583,209.634197754483,-192.44259634358372,202.62698763813447,209.16045543699823,197.6554195934683,-202.04341278850256
```

In the example above:

```text
Point ID = 0
True Cluster = 8

Feature 1 = -127.64
Feature 2 = -112.93
Feature 3 = -123.49
...
Feature 10 = 120.42
```

### Generating Your Own Dataset

The BFR algorithm works best when clusters are approximately Gaussian and dimensions are independent.

You can generate synthetic datasets by:

1. Creating random cluster centroids.
2. Sampling points from normal distributions around each centroid.
3. Adding a small percentage of outliers.
4. Assigning each point a cluster label.

Store the generated data as:

```text
data/clustering_data.txt
```

---

## BFR Algorithm Overview

The implementation follows the standard BFR workflow.

### Discard Set (DS)

Represents well-defined clusters whose individual points can be discarded after computing summary statistics:

* N
* SUM
* SUMSQ

### Compression Set (CS)

Intermediate clusters that are not yet merged into the main clusters.

### Retained Set (RS)

Points that cannot confidently be assigned to any cluster and are treated as potential outliers.

---

## Clustering Workflow

### Initialization

1. Load the first chunk of data.
2. Run K-Means with a large K.
3. Move singleton clusters into the Retained Set.
4. Run K-Means again with the target number of clusters.
5. Create the initial Discard Set.

### Incremental Processing

For each incoming chunk:

1. Assign points to DS clusters using Mahalanobis distance.
2. Assign remaining points to CS clusters.
3. Move unmatched points to RS.
4. Recluster RS points.
5. Merge nearby CS clusters.

### Finalization

1. Merge compatible CS clusters into DS clusters.
2. Generate final cluster assignments.
3. Mark remaining outliers as -1.

---

## Requirements

* Python 3.6+
* Apache Spark
* NumPy
* Scikit-Learn

Install dependencies:

```bash
pip install numpy scikit-learn pyspark
```

---

## Running the Project

```bash
spark-submit task.py data/clustering_data.txt <num_clusters> output.txt
```

Example:

```bash
spark-submit task.py data/clustering_data.txt 10 output.txt
```

---

## Output

The output contains:

### Intermediate Statistics

```text
The intermediate results:

The intermediate results:
Round 1: 64459,0,0,3
Round 2: 128898,0,0,26
Round 3: 193330,3,12,44
Round 4: 257775,1,30,43
Round 5: 322222,1,47,43

```

### Final Cluster Assignments

```text
The clustering results:
0,7
1,0
2,2
3,8
4,3
5,3
6,1
...
...
...

```

---

## Results

| Metric              | Value         |
| ------------------- | ------------- |
| Clustering Accuracy | 99.982%       |
| Runtime             | 73.09 seconds |

### Performance Highlights

* Accuracy: **0.999823**
* Runtime: **73.09 seconds**
* Efficient incremental clustering
* High-quality cluster recovery
* Robust outlier handling

---

## Technologies

* Python
* Apache Spark
* NumPy
* Scikit-Learn
* K-Means
* Mahalanobis Distance
* BFR Algorithm

---

## Applications

* Customer segmentation
* Anomaly detection
* Large-scale clustering
* Streaming analytics
* Behavioral analysis
* High-dimensional data mining

---
