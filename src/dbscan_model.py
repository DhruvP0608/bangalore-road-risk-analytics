import pandas as pd
import numpy as np

from sklearn.cluster import DBSCAN


def run_dbscan_by_ward(df):

    results = []

    cluster_id = 0

    wards = df['ward'].unique()


    for ward in wards:

        ward_df = df[df['ward']==ward].copy()


        if len(ward_df) < 100:
            continue


        if len(ward_df) > 3000:

            ward_df = ward_df.sample(
                3000,
                random_state=42
            )


        coords = ward_df[['latitude','longitude']].to_numpy()

        coords_rad = np.radians(coords)


        db = DBSCAN(
            eps=0.0015,
            min_samples=15,
            metric='haversine',
            algorithm='ball_tree'
        )


        labels = db.fit_predict(coords_rad)


        ward_df['cluster'] = labels


        # Replace local cluster numbers with global ones
        unique_clusters = set(labels)

        for c in unique_clusters:

            if c == -1:
                continue

            ward_df.loc[
                ward_df['cluster']==c,
                'cluster'
            ] = cluster_id

            cluster_id += 1


        results.append(ward_df)


    final_df = pd.concat(results)

    return final_df



def analyze_clusters(cluster_df):

    clusters = cluster_df[cluster_df['cluster'] != -1]


    cluster_counts = clusters.groupby(
        ['ward','cluster']
    ).size().reset_index(name='alert_count')


    return cluster_counts



def assign_risk_levels(cluster_counts):

    def risk(x):

        if x > 800:

            return "High Risk"

        elif x > 300:

            return "Medium Risk"

        else:

            return "Low Risk"


    cluster_counts['risk_level'] = cluster_counts['alert_count'].apply(risk)


    return cluster_counts