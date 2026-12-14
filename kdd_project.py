"""
KDD Practical Lesson 1: Customer Segmentation with K-Means

What this script demonstrates:
1. Data selection
2. Data quality checks (missing values and duplicates)
3. Data transformation (standardization)
4. Data mining (K-Means clustering)
5. Pattern evaluation (Silhouette Score)
6. Knowledge presentation (scatter plot)
7. Knowledge utilization (customer-cluster profiles)

Requirements:
    pip install pandas matplotlib scikit-learn

Run:
    python kdd_practical_lesson_1.py
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def main():
    # ============================================================
    # STEP 1: DATA SELECTION
    # Create a small example dataset of eight supermarket customers.
    # Income is annual income in DH. Spending is a score from 1 to 100.
    # ============================================================

    data = {
        "Customer": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
        "Age": [22, 25, 45, 42, 23, 50, 28, 48],
        "Income": [30000, 35000, 80000, 75000, 32000, 90000, 40000, 85000],
        "Spending": [85, 90, 30, 35, 80, 20, 75, 25],
    }

    df = pd.DataFrame(data)

    print("=" * 65)
    print("KDD PRACTICAL LESSON 1: CUSTOMER SEGMENTATION")
    print("=" * 65)

    print("\nSTEP 1 - ORIGINAL DATASET")
    print(df.to_string(index=False))

    # Select the variables relevant to our question:
    # "Can we group customers according to income and spending?"
    features = df[["Income", "Spending"]].copy()

    # ============================================================
    # STEP 2: DATA CLEANING / PREPROCESSING
    # Check for missing values and duplicate feature rows.
    # This example dataset is already clean, so no rows are removed.
    # ============================================================

    print("\nSTEP 2 - DATA QUALITY CHECKS")

    print("\nMissing values per column:")
    print(features.isnull().sum())

    print("\nNumber of duplicated feature rows:")
    print(features.duplicated().sum())

    # Handle missing values if they exist.
    # Median imputation is used here as a simple demonstration.
    # For real research, choose an imputation method based on the data.
    for column in features.columns:
        if features[column].isnull().any():
            median_value = features[column].median()
            features[column] = features[column].fillna(median_value)
            print(f"Filled missing values in {column} with median: {median_value}")

    # Note: We do not automatically delete duplicates here.
    # In real datasets, repeated rows may represent legitimate events.
    # First determine what one row represents.

    # ============================================================
    # STEP 3: DATA TRANSFORMATION
    # Standardize Income and Spending so their scales are comparable.
    # ============================================================

    print("\nSTEP 3 - DATA TRANSFORMATION")

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    standardized_df = pd.DataFrame(
        X,
        columns=["Income_standardized", "Spending_standardized"]
    )
    print(standardized_df.round(3).to_string(index=False))

    # ============================================================
    # STEP 4: DATA MINING
    # Apply K-Means to discover two customer groups.
    # K=2 is chosen only to keep this introductory example simple.
    # In real work, investigate and justify the number of clusters.
    # ============================================================

    print("\nSTEP 4 - K-MEANS CLUSTERING")

    model = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )

    clusters = model.fit_predict(X)
    df["Cluster"] = clusters

    print("\nCustomer assignments:")
    print(df.to_string(index=False))

    # ============================================================
    # STEP 5: PATTERN EVALUATION
    # Calculate the Silhouette Score.
    # Higher values generally indicate better-separated clusters.
    # ============================================================

    print("\nSTEP 5 - PATTERN EVALUATION")

    score = silhouette_score(X, clusters)
    print(f"Silhouette Score: {score:.3f}")

    if score > 0.5:
        print("Interpretation: The clusters are reasonably well separated.")
    elif score > 0.25:
        print("Interpretation: The clustering structure is present but may be weak.")
    else:
        print("Interpretation: The clusters may overlap; investigate further.")

    # ============================================================
    # STEP 6 - KNOWLEDGE PRESENTATION
    # Plot customers using their original Income and Spending values.
    # Color indicates the cluster assigned by K-Means.
    # ============================================================

    print("\nSTEP 6 - KNOWLEDGE PRESENTATION")
    print("A scatter plot will open. Each point represents one customer.")

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        df["Income"],
        df["Spending"],
        c=df["Cluster"],
        cmap="viridis",
        s=120,
        edgecolors="black"
    )

    # Add customer labels beside points.
    for _, row in df.iterrows():
        plt.annotate(
            row["Customer"],
            (row["Income"], row["Spending"]),
            xytext=(6, 6),
            textcoords="offset points"
        )

    plt.xlabel("Annual Income (DH)")
    plt.ylabel("Spending Score (1-100)")
    plt.title("Customer Segmentation using K-Means")
    plt.grid(alpha=0.25)
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.show()

    # ============================================================
    # STEP 7 - KNOWLEDGE UTILIZATION
    # Summarize each cluster to help interpret its characteristics.
    # ============================================================

    print("\nSTEP 7 - CUSTOMER PROFILES / KNOWLEDGE UTILIZATION")

    profiles = (
        df.groupby("Cluster")[["Age", "Income", "Spending"]]
        .mean()
        .round(2)
    )

    print("\nAverage characteristics of each cluster:")
    print(profiles)

    print("\nPossible interpretation:")
    for cluster_id, row in profiles.iterrows():
        print(
            f"Cluster {cluster_id}: average income = {row['Income']:.0f} DH; "
            f"average spending score = {row['Spending']:.1f}."
        )

    print("\nIMPORTANT:")
    print("- Cluster numbers (0 and 1) are arbitrary labels.")
    print("- This is a tiny artificial dataset for learning, not a business conclusion.")
    print("- A real study needs representative data and stronger validation.")
    print("\nKDD practical lesson completed!")


if __name__ == "__main__":
    main()
