"""
Digital Banking User Behaviour Segmentation
Reproducible end-to-end analysis using synthetic data.
Run from project root: python src/run_analysis.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "digital_banking_users.csv"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
features = [c for c in df.columns if c != "USER_ID"]
X = df[features].copy()
for col in features:
    X[col] = X[col].fillna(X[col].median())

skewed = ["MONTHLY_TRANSACTION_VALUE", "AVG_ACCOUNT_BALANCE",
          "TRANSACTIONS_PER_MONTH", "BILL_PAYMENTS", "P2P_TRANSFERS",
          "CARD_PAYMENTS", "MOBILE_TOPUPS", "SAVINGS_TRANSFERS",
          "INVESTMENT_ACTIONS", "FAILED_LOGIN_ATTEMPTS",
          "SUPPORT_TICKETS", "OVERDRAFT_EVENTS"]
for col in skewed:
    X[col] = np.log1p(X[col])

X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
labels = kmeans.fit_predict(X_scaled)
sil = silhouette_score(X_scaled, labels, sample_size=1500, random_state=42)

hierarchical = AgglomerativeClustering(n_clusters=3, linkage="ward")
hier_labels = hierarchical.fit_predict(X_scaled)
hier_sil = silhouette_score(X_scaled, hier_labels, sample_size=1500, random_state=42)
ari = adjusted_rand_score(labels, hier_labels)

result = df.copy()
result["CLUSTER"] = labels
result.to_csv(ROOT / "data" / "digital_banking_users_clustered.csv", index=False)
print(f"K-Means silhouette: {sil:.3f}")
print(f"Agglomerative silhouette: {hier_sil:.3f}")
print(f"Adjusted Rand Index: {ari:.3f}")
print("Cluster sizes:")
print(pd.Series(labels).value_counts().sort_index())

plt.figure(figsize=(7, 5))
for cluster in np.unique(labels):
    mask = labels == cluster
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], s=9, alpha=.55, label=f"Cluster {cluster}")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.legend()
plt.title("Digital banking user segments")
plt.tight_layout()
plt.savefig(FIG / "pca_clusters_reproduced.png", dpi=160)
