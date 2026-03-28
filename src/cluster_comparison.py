import pandas as pd
import time

from sklearn.cluster import DBSCAN
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def run_algorithm_comparison():

    print("Running clustering comparison (safe mode)...")

    df = pd.read_csv(
        "output/clustered_points.csv"
    )


# SAMPLE DATA (CRITICAL FIX)

    if len(df) > 3000:

        df = df.sample(
            3000,
            random_state=42
        )


    X = df[['latitude','longitude']]


    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)



# DBSCAN

    start = time.time()

    db = DBSCAN(
        eps=0.3,
        min_samples=10
    )

    db_labels = db.fit_predict(X_scaled)

    db_time = time.time() - start


    db_clusters = len(
        set(db_labels)
    ) - (1 if -1 in db_labels else 0)


    try:

        db_score = silhouette_score(
            X_scaled,
            db_labels
        )

    except:

        db_score = 0



# KMEANS (SAFE SIZE)

    start = time.time()

    km = KMeans(

        n_clusters=8,

        random_state=42,

        n_init=10

    )

    km_labels = km.fit_predict(
        X_scaled
    )

    km_time = time.time() - start

    km_clusters = len(
        set(km_labels)
    )

    km_score = silhouette_score(
        X_scaled,
        km_labels
    )



# HIERARCHICAL (SAFE VERSION)

    start = time.time()

    hc = AgglomerativeClustering(

        n_clusters=6   # reduced

    )

    hc_labels = hc.fit_predict(
        X_scaled
    )

    hc_time = time.time() - start

    hc_clusters = len(
        set(hc_labels)
    )

    hc_score = silhouette_score(
        X_scaled,
        hc_labels
    )



# SAVE RESULTS

    results = pd.DataFrame({

        "algorithm":[
            "DBSCAN",
            "KMeans",
            "Hierarchical"
        ],

        "clusters":[
            db_clusters,
            km_clusters,
            hc_clusters
        ],

        "silhouette":[
            round(db_score,3),
            round(km_score,3),
            round(hc_score,3)
        ],

        "execution_time":[
            round(db_time,4),
            round(km_time,4),
            round(hc_time,4)
        ]

    })


    results.to_csv(

        "output/algorithm_comparison.csv",

        index=False

    )


    print("Algorithm comparison completed safely.")