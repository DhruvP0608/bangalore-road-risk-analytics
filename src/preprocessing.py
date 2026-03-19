import pandas as pd


def load_data(path):

    df = pd.read_csv(path)

    return df


def create_risk_features(df):

    risk_map = {
        'UFCW':3,
        'FCW':3,
        'PCW':3,
        'HMW':2,
        'LDWL':2,
        'LDWR':2,
        'Overspeed':2
    }

    df['risk_score'] = df['alarm_type'].map(risk_map)


    def speed_risk(x):

        if x < 30:
            return 1
        elif x < 60:
            return 2
        else:
            return 3

    df['speed_risk'] = df['speed'].apply(speed_risk)


    df['peak_hour'] = df['hour'].apply(
        lambda x: 1 if 7<=x<=11 or 17<=x<=22 else 0
    )

    return df


def prepare_cluster_data(df):

    cluster_df = df[['latitude','longitude','risk_score']]

    return cluster_df