import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def process_data(data_dir="./data"):

    print("Loading datasets...")
    # Load datasets
    members = pd.read_csv(os.path.join(data_dir, "members_v3.csv"))
    transactions = pd.read_csv(
        os.path.join(data_dir, "transactions.csv"), nrows=1000000
    )
    user_logs = pd.read_csv(os.path.join(data_dir, "user_logs.csv"), nrows=1000000)
    train_labels = pd.read_csv(os.path.join(data_dir, "train.csv"))

    print("cleaning demographics data...")
    # Handle outlier ages
    members["bd"] = members["bd"].apply(lambda x: x if 10 <= x <= 90 else np.nan)
    members["bd_missing"] = members["bd"].isnull().astype(int)
    members["bd"].fillna(members["bd"].median(), inplace=True)

    print("Engineering features from transactions...")
    # Aggrigating transiction history to capture fininical behavior
    trans_agg = (
        transactions.groupby("msno")
        .agg(
            cumulative_revenue=("actual_amount_paid", "sum"),
            cancel_frequency=("is_cancel", "sum"),
            auto_renew_consistency=("is_auto_renew", "mean"),
        )
        .reset_index()
    )

    print("Engineering behavioral features ...")
    # Extracting engagement metrics from listening logs
    logs_agg = (
        user_logs.groupby("msno")
        .agg(
            avg_daily_seconds=("total_secs", "mean"),
            total_unique_songs=("num_unq", "sum"),
            days_active=("date", "nunique"),
        )
        .reset_index()
    )

    print("Merging datasets...")
    df = train_labels.merge(members, on="msno", how="left")
    df = df.merge(trans_agg, on="msno", how="left")
    df = df.merge(logs_agg, on="msno", how="left")

    # fill missing values
    df.fillna(0, inplace=True)

    # drop columns that are not useful for modeling
    cols_to_drop = [
        "city",
        "gender",
        "registered_via",
        "registration_init_time",
        "expiration_date",
    ]
    df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

    return df


def build_rfe_segments(df, n_clusters=3):
    """
    Implements Recency, Frequency, Engagement (RFE) clustering.
    """
    print("Executing RFE Clustering...")
    rfe_features = df[["days_active", "total_unique_songs", "avg_daily_seconds"]]

    scaler = StandardScaler()
    rfe_scaled = scaler.fit_transform(rfe_features)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["rfe_cluster"] = kmeans.fit_predict(rfe_scaled)

    return df


if __name__ == "__main__":
    os.makedirs("./data", exist_ok=True)

    processed_df = process_data()
    processed_df = build_rfe_segments(processed_df)

    # Save processed data for the modeling script
    processed_df.to_csv("./data/processed_features.csv", index=False)
    print("Data pipeline complete. Saved to./data/processed_features.csv")
