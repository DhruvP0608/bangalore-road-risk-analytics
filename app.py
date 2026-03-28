from flask import Flask, render_template
import pandas as pd

app = Flask(__name__)


@app.route('/')
def dashboard():

    # Load datasets first
    ward = pd.read_csv(
        "output/ward_summary.csv"
    )

    time = pd.read_csv(
        "output/time_summary.csv"
    )

    hotspots = pd.read_csv(
        "output/hotspot_summary.csv"
    )


    # Core metrics
    total_alerts = ward['alerts'].sum()

    high_risk = len(
        hotspots[hotspots['risk_level']=="High Risk"]
    )

    ward_count = len(ward)

    peak_hour = time.loc[
        time['alerts'].idxmax()
    ]['hour']


    # Insights
    filtered_wards = ward[
        (ward['ward']!="other") &
        (ward['ward']!="Other")
    ]

    top_ward = filtered_wards.iloc[0]['ward']

    top_alerts = filtered_wards.iloc[0]['alerts']

    total_clusters = len(hotspots)


    return render_template(

        "dashboard.html",

        wards=ward.head(8).to_dict(orient="records"),

        total_alerts=int(total_alerts),

        high_risk=int(high_risk),

        ward_count=int(ward_count),

        peak_hour=str(int(peak_hour))+":00",

        time_data=time.to_dict(orient="records"),

        top_ward=top_ward,

        top_alerts=int(top_alerts),

        clusters=int(total_clusters)

    )


@app.route('/map')
def map():

    centroids = pd.read_csv(
        "output/cluster_centroids.csv"
    )

    hotspot = pd.read_csv(
        "output/hotspot_summary.csv"
    )

    merged = centroids.merge(

        hotspot,

        on=['ward','cluster']

    )

    return render_template(

        "map.html",

        data=merged.to_dict(orient="records")

    )


@app.route('/wards')
def wards():

    ward = pd.read_csv(
        "output/ward_summary.csv"
    )

    return render_template(

        "wards.html",

        data=ward.to_dict(orient="records")

    )


@app.route('/time')
def time_analysis():

    time = pd.read_csv(
        "output/time_summary.csv"
    )

    peak_hour = time.loc[
        time['alerts'].idxmax()
    ]['hour']

    avg_alerts = int(
        time['alerts'].mean()
    )

    return render_template(

        "time.html",

        time_data=time.to_dict(
            orient="records"
        ),

        peak_hour=str(int(peak_hour))+":00",

        avg_alerts=avg_alerts

    )


@app.route('/tech')
def tech():

    comparison = pd.read_csv(
        "output/algorithm_comparison.csv"
    )

    return render_template(

        "tech.html",

        results=comparison.to_dict(
            orient="records"
        )

    )


@app.route('/about')
def about():

    return render_template(
        "about.html"
    )


if __name__=="__main__":

    app.run(debug=True)