# imports + data-reading
import sys
import math
import random
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans
from pyspark import SparkContext

# Fixed seed so results are repeatable
RANDOM_SEED = 553

# Small value to avoid division error
EPS = 1e-10


def parse_line(line):
    """
    Convert one line of the input file into:
        (point_id, true_label, feature_vector)

    Input format:
        id,label,f1,f2,f3,...
    """
    parts = line.strip().split(",")

    point_id = int(parts[0])
    true_label = int(parts[1])  # true cluster
    features = np.array([float(x) for x in parts[2:]], dtype=float)

    return point_id, true_label, features


def pseudo_random_key(pid, seed=RANDOM_SEED):
    """
    Create a deterministic 'random-looking' number for a point id.
    We use this to shuffle data with Spark.

    The same point id will always get the same key.
    """
    x = (pid + seed) & 0x7FFFFFFF
    x = (1103515245 * x + 12345) & 0x7FFFFFFF
    return x / float(0x7FFFFFFF)


def load_data_with_spark(sc, input_file):
    # read all non-empty lines
    rdd = sc.textFile(input_file).filter(lambda line: line.strip() != "")

    # consider only numeric rows
    rdd = rdd.filter(lambda line: line.strip() and line.strip()[0].isdigit())

    # parse each line
    parsed = rdd.map(parse_line)

    # Just shuffling the data - Attach a deterministic pseudo-random key, sort by it and then remove the key
    randomized = (
        parsed.map(lambda row: (pseudo_random_key(row[0]), row))
        .sortByKey(numPartitions=1)
        .values()
    )

    # Collect the shuffled data to the driver as a python list
    data = randomized.collect()
    return data


def split_into_chunks(data, num_chunks=5):
    n = len(data)

    # Size of each chunk, except maybe the last one
    base = n // num_chunks

    chunks = []

    # first 4 chunks get exactly base points
    for i in range(num_chunks - 1):
        start = i * base
        end = (i + 1) * base
        chunks.append(data[start:end])

    # Last chunk gets the remaining points
    chunks.append(data[(num_chunks - 1) * base:])

    return chunks


# BFR stores summaries of clusters - we are not storing full points, just storing 3 numbers per partition - later needed for calculation of centroid and variance without storing all the data points

def new_summary(dim):
    """
    Create an empty cluster summary.

    dim = number of features (dimensions)
    """
    return {
        "N": 0,
        "SUM": np.zeros(dim),
        "SUMSQ": np.zeros(dim),
        "points": set()
    }


def add_point_to_summary(summary, pid, x):
    summary["N"] += 1
    summary["SUM"] += x
    summary["SUMSQ"] += x ** 2
    summary["points"].add(pid)


def build_summary_from_points(points, dim):
    """
    Build a summary from a list of points.

    points = [(pid, label, features), ...]
    """
    summary = new_summary(dim)

    for pid, _, x in points:
        add_point_to_summary(summary, pid, x)

    return summary


def merge_summaries(a, b):
    """
    Merge two clusters into one.

    Used when merging CS clusters or merging CS into DS.
    """
    return {
        "N": a["N"] + b["N"],
        "SUM": a["SUM"] + b["SUM"],
        "SUMSQ": a["SUMSQ"] + b["SUMSQ"],
        "points": a["points"] | b["points"]
    }


# Which cluster does the point belong to?
def centroid(summary):
    return summary["SUM"] / summary["N"]


def std_vector(summary):
    c = centroid(summary)

    variance = summary["SUMSQ"] / summary["N"] - c * c

    # Avoiding negative value or zero values
    variance = np.maximum(variance, EPS)

    return np.sqrt(variance)


'''
If a dimension has high variance --> less important
If a dimension has low variance --> more important
'''
def mahalanobis_distance_point_to_cluster(x, summary):
    c = centroid(summary)
    s = std_vector(summary)
    return np.sqrt(np.sum(((x - c) / s) ** 2))


def cluster_distance(a, b):
    merged = merge_summaries(a, b)

    c1 = centroid(a)
    c2 = centroid(b)

    s = std_vector(merged)

    return np.sqrt(np.sum(((c1 - c2) / s) ** 2))


def closest_cluster(x, clusters):
    best_id = None
    best_dist = float("inf")

    for cid, summary in clusters.items():
        d = mahalanobis_distance_point_to_cluster(x, summary)

        if d < best_dist:
            best_dist = d
            best_id = cid

    return best_id, best_dist


def run_kmeans(points, k, seed=RANDOM_SEED):
    if len(points) == 0:
        return np.array([], dtype=int)

    k = max(1, min(k, len(points)))
    X = np.vstack([p[2] for p in points])

    km = KMeans(
        n_clusters=k,
        random_state=seed,
        n_init=10,
        max_iter=300
    )
    labels = km.fit_predict(X)
    return labels


def group_points_by_label(points, labels):
    groups = defaultdict(list)
    for p, lbl in zip(points, labels):
        groups[int(lbl)].append(p)
    return groups


# BFR algorithm
def initialize_bfr(first_chunk, n_cluster, dim, point_assignments):
    """
    Initialization step for BFR.

    Input:
        first_chunk: first 20% of the data
        n_cluster: number of final clusters
        dim: number of dimensions
        point_assignments: dictionary {point_id: cluster_id}

    Output:
        ds_clusters: main clusters (Discard Set)
        cs_clusters: compressed subclusters
        rs_points: remaining isolated points
        next_cs_id: next available CS cluster id
    """
    ds_clusters = {}
    cs_clusters = {}
    rs_points = {}

    # Step - 1: Run KMeans with a large K on the first chunk
    large_k = min(max(1, 5 * n_cluster), len(first_chunk))
    labels = run_kmeans(first_chunk, large_k)
    groups = group_points_by_label(first_chunk, labels)

    # Step - 2: Move singleton clusters to RS, keep only clusters with more than one point
    non_singletons = []

    for _, pts in groups.items():
        if len(pts) == 1:
            pid, _, x = pts[0]
            rs_points[pid] = x
        else:
            non_singletons.extend(pts)

    # Step - 3: Run KMeans again on non-singleton points using K = n_cluster to create DS
    if len(non_singletons) > 0:
        k2 = min(max(1, n_cluster), len(non_singletons))
        labels2 = run_kmeans(non_singletons, k2)
        groups2 = group_points_by_label(non_singletons, labels2)

        ds_id = 0
        for lbl in sorted(groups2.keys()):
            pts = groups2[lbl]
            summary = build_summary_from_points(pts, dim)
            ds_clusters[ds_id] = summary

            # Record the final assignment for these points
            for pid, _, _ in pts:
                point_assignments[pid] = ds_id

            ds_id += 1

    # Step - 4: Run KMeans on RS to create CS and RS again
    next_cs_id = 0
    if len(rs_points) > 1:
        rs_list = [(pid, -1, feat) for pid, feat in rs_points.items()]
        large_k_rs = min(max(1, 5 * n_cluster), len(rs_list))
        labels3 = run_kmeans(rs_list, large_k_rs)
        groups3 = group_points_by_label(rs_list, labels3)

        rs_points = {}

        for _, pts in groups3.items():
            if len(pts) == 1:
                pid, _, x = pts[0]
                rs_points[pid] = x
            else:
                cs_clusters[next_cs_id] = build_summary_from_points(pts, dim)
                next_cs_id += 1

    return ds_clusters, cs_clusters, rs_points, next_cs_id


def recluster_rs_into_cs(rs_points, cs_clusters, dim, n_cluster, next_cs_id):
    """
    Take the retained set (RS) and try to find new compressed clusters (CS).

    Input:
        rs_points   -> dictionary {point_id: feature_vector}
        cs_clusters -> current CS clusters, each stored as a summary
        dim         -> number of dimensions
        n_cluster   -> final number of clusters
        next_cs_id  -> next available CS cluster ID

    Output:
        new_rs      -> updated RS after removing multi-point groups
        cs_clusters -> updated CS dictionary
        next_cs_id  -> updated CS id counter
    """
    if len(rs_points) <= 1:
        return rs_points, cs_clusters, next_cs_id

    # Convert RS dictionary into list of tuples like:
    # [(pid, label, features), ...]
    rs_list = [(pid, -1, feat) for pid, feat in rs_points.items()]

    # Use a large K to over-split the RS
    large_k = min(max(1, 5 * n_cluster), len(rs_list))

    # Run KMeans on the RS points
    labels = run_kmeans(rs_list, large_k)

    # Group points by their KMeans label
    groups = group_points_by_label(rs_list, labels)

    # This will store points that are still singletons
    new_rs = {}

    for _, pts in groups.items():
        if len(pts) == 1:
            # Still isolated, keep it in RS
            pid, _, x = pts[0]
            new_rs[pid] = x
        else:
            # A dense group of 2+ points becomes a CS cluster
            cs_clusters[next_cs_id] = build_summary_from_points(pts, dim)
            next_cs_id += 1

    return new_rs, cs_clusters, next_cs_id


def merge_close_cs_clusters(cs_clusters, threshold):
    """
    Merge CS clusters that are close enough.

    Input:
        cs_clusters -> dictionary {cs_id: cluster_summary}
        threshold   -> Mahalanobis distance cutoff

    Output:
        updated cs_clusters
    """
    if len(cs_clusters) < 2:
        return cs_clusters

    merged_any = True

    # Keep trying to merge until no more merges are possible
    while merged_any and len(cs_clusters) > 1:
        merged_any = False
        ids = list(cs_clusters.keys())

        best_pair = None
        best_dist = float("inf")

        # Check every pair of CS clusters
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a = ids[i]
                b = ids[j]
                d = cluster_distance(cs_clusters[a], cs_clusters[b])

                if d < best_dist:
                    best_dist = d
                    best_pair = (a, b)

        # If the closest pair is close enough, merge them
        if best_pair is not None and best_dist < threshold:
            a, b = best_pair
            cs_clusters[a] = merge_summaries(cs_clusters[a], cs_clusters[b])
            del cs_clusters[b]
            merged_any = True

    return cs_clusters


def merge_cs_into_ds(ds_clusters, cs_clusters, point_assignments, threshold):
    """
    Merge CS clusters into DS clusters if they are close enough.

    Input:
        ds_clusters      -> main trusted clusters
        cs_clusters      -> compressed clusters
        point_assignments -> final assignment dictionary {point_id: cluster_id}
        threshold        -> Mahalanobis distance cutoff

    Output:
        updated ds_clusters
        updated cs_clusters
        updated point_assignments
    """
    # If one side is empty, nothing to do
    if len(ds_clusters) == 0 or len(cs_clusters) == 0:
        return ds_clusters, cs_clusters, point_assignments

    merged_any = True

    # Keep trying merges until no more valid merges remain
    while merged_any and len(cs_clusters) > 0:
        merged_any = False

        best_pair = None
        best_dist = float("inf")

        # Find the closest CS - DS pair
        for cs_id, cs_summary in cs_clusters.items():
            for ds_id, ds_summary in ds_clusters.items():
                d = cluster_distance(cs_summary, ds_summary)

                if d < best_dist:
                    best_dist = d
                    best_pair = (cs_id, ds_id)

        # Merge only if the closest pair is close enough
        if best_pair is not None and best_dist < threshold:
            cs_id, ds_id = best_pair

            # Merge CS summary into DS summary
            ds_clusters[ds_id] = merge_summaries(ds_clusters[ds_id], cs_clusters[cs_id])

            # Update final assignments for all points in that CS cluster
            for pid in cs_clusters[cs_id]["points"]:
                point_assignments[pid] = ds_id

            # Remove the CS cluster after merging
            del cs_clusters[cs_id]
            merged_any = True

    return ds_clusters, cs_clusters, point_assignments


def process_chunk(chunk, ds_clusters, cs_clusters, rs_points, point_assignments, dim, n_cluster, next_cs_id):
    # Threshold = 2*sqrt(d)
    threshold = 2.0 * math.sqrt(dim)

    # Step - 1 - 3: try DS, then CS, else RS
    for pid, _, x in chunk:
        # First try DS
        ds_id, ds_dist = closest_cluster(x, ds_clusters)
        if ds_id is not None and ds_dist < threshold:
            add_point_to_summary(ds_clusters[ds_id], pid, x)
            point_assignments[pid] = ds_id
            continue

        # If not DS, try CS
        cs_id, cs_dist = closest_cluster(x, cs_clusters)
        if cs_id is not None and cs_dist < threshold:
            add_point_to_summary(cs_clusters[cs_id], pid, x)
            continue

        # otherwise keep in RS
        rs_points[pid] = x

    # Step - 4: Recluster RS into CS clusters
    rs_points, cs_clusters, next_cs_id = recluster_rs_into_cs(rs_points, cs_clusters, dim, n_cluster, next_cs_id)

    # Step - 5: Merge close CS clusters
    cs_clusters = merge_close_cs_clusters(cs_clusters, threshold)

    return ds_clusters, cs_clusters, rs_points, point_assignments, next_cs_id


def collect_round_stats(ds_clusters, cs_clusters, rs_points):
    ds_points = sum(c["N"] for c in ds_clusters.values())
    cs_clusters_count = len(cs_clusters)
    cs_points = sum(c["N"] for c in cs_clusters.values())
    rs_points_count = len(rs_points)

    return ds_points, cs_clusters_count, cs_points, rs_points_count


def write_output(output_file, round_stats, point_assignments, all_point_ids):
    with open(output_file, "w") as f:
        f.write("The intermediate results:\n")

        for i, stats in enumerate(round_stats, start=1):
            ds_points, cs_clusters_count, cs_points, rs_points_count = stats
            f.write(f"Round {i}: {ds_points},{cs_clusters_count},{cs_points},{rs_points_count}\n")

        f.write("\n")
        f.write("The clustering results:\n")

        for pid in sorted(all_point_ids):
            cluster_id = point_assignments.get(pid, -1)
            f.write(f"{pid},{cluster_id}\n")


def main():
    """
    Main program:
    1) Read command-line arguments
    2) Load and shuffle data with Spark
    3) Split into 5 chunks
    4) Run BFR initialization on first chunk
    5) Process remaining chunks
    6) Final merge CS -> DS
    7) Write output file
    """
    if len(sys.argv) != 4:
        print(
            "Usage: spark-submit task.py <input_file> <n_cluster> <output_file>",
            file=sys.stderr
        )
        sys.exit(1)

    input_file = sys.argv[1]
    n_cluster = int(sys.argv[2])
    output_file = sys.argv[3]

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Start spark
    sc = SparkContext.getOrCreate()
    sc.setLogLevel("WARN")

    # load data and shuffle it
    data = load_data_with_spark(sc, input_file)

    if not data:
        with open(output_file, "w") as f:
            f.write("The intermediate results:\n\nThe clustering results:\n")
        sc.stop()
        return

    dim = len(data[0][2])
    all_point_ids = [p[0] for p in data]

    # Initially, every point is unassigned
    point_assignments = {pid: -1 for pid in all_point_ids}

    # split into 5 chunks
    chunks = split_into_chunks(data, num_chunks=5)

    # Round 1: initialization
    ds_clusters, cs_clusters, rs_points, next_cs_id = initialize_bfr(
        chunks[0], n_cluster, dim, point_assignments
    )

    round_stats = []
    round_stats.append(collect_round_stats(ds_clusters, cs_clusters, rs_points))

    # Process remaining rounds
    for chunk in chunks[1:]:
        ds_clusters, cs_clusters, rs_points, point_assignments, next_cs_id = process_chunk(
            chunk,
            ds_clusters,
            cs_clusters,
            rs_points,
            point_assignments,
            dim,
            n_cluster,
            next_cs_id
        )

        round_stats.append(collect_round_stats(ds_clusters, cs_clusters, rs_points))

    # Final merge CS into DS
    threshold = 2.0 * math.sqrt(dim)
    ds_clusters, cs_clusters, point_assignments = merge_cs_into_ds(
        ds_clusters, cs_clusters, point_assignments, threshold
    )

    # Write final output
    write_output(output_file, round_stats, point_assignments, all_point_ids)

    sc.stop()


if __name__ == "__main__":
    main()