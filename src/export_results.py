import pandas as pd


def generate_cluster_centroids(cluster_df):

    clusters = cluster_df[cluster_df['cluster'] != -1]

    centroids = clusters.groupby(
        ['ward','cluster']
    ).agg({

        'latitude':'mean',
        'longitude':'mean'

    }).reset_index()


    return centroids



def generate_ward_summary(df):

    ward_summary = df.groupby(
        'ward'
    ).size().reset_index(name='alerts')


    ward_summary = ward_summary.sort_values(
        by='alerts',
        ascending=False
    )


    # Risk classification
    def risk_level(x):

        if x > 8000:
            return "High"

        elif x > 3000:
            return "Medium"

        else:
            return "Low"


    ward_summary['risk'] = ward_summary[
        'alerts'
    ].apply(risk_level)


    return ward_summary


def generate_time_summary(df):

    time_summary = df.groupby(
        'hour'
    ).size().reset_index(name='alerts')


    return time_summary