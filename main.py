from src.preprocessing import load_data, create_risk_features
from src.dbscan_model import run_dbscan_by_ward, analyze_clusters, assign_risk_levels
from src.cluster_comparison import run_algorithm_comparison

from src.export_results import (
    generate_cluster_centroids,
    generate_ward_summary,
    generate_time_summary
)

import pandas as pd


DATA_PATH = "data/bangalore_accidents_cleaned.csv"


def main():

    print("\n========== DWDM ACCIDENT RISK ENGINE ==========")

    print("\n[1] Loading dataset...")

    df = load_data(DATA_PATH)

    print("Records loaded:", df.shape)


    print("\n[2] Creating engineered features...")

    df = create_risk_features(df)


    print("\n[3] Running DBSCAN ward clustering (safe mode)...")

    cluster_df = run_dbscan_by_ward(df)

    print("Clustered records:", cluster_df.shape)


    print("\n[4] Analyzing clusters...")

    cluster_counts = analyze_clusters(cluster_df)

    cluster_counts = assign_risk_levels(cluster_counts)

    print("\nTop clusters:")

    print(cluster_counts.head(15))


    print("\n[5] Preparing frontend datasets...")

    centroids = generate_cluster_centroids(cluster_df)

    ward_summary = generate_ward_summary(df)

    time_summary = generate_time_summary(df)


    print("\n[6] Saving outputs...")

    cluster_df.to_csv(
        "output/clustered_points.csv",
        index=False
    )


    cluster_counts.to_csv(
        "output/hotspot_summary.csv",
        index=False
    )


    centroids.to_csv(
        "output/cluster_centroids.csv",
        index=False
    )


    ward_summary.to_csv(
        "output/ward_summary.csv",
        index=False
    )


    time_summary.to_csv(
        "output/time_summary.csv",
        index=False
    )


    print("\nAll outputs saved successfully")


    print("\n========== ENGINE COMPLETE ==========")
    
    run_algorithm_comparison()

if __name__ == "__main__":

    main()