"""
Project 3: Unsupervised Learning - Retail Order/Customer Segmentation
DecodeLabs Data Science Industrial Training Kit - Batch 2026

NOTE ON GRANULARITY
--------------------
The dataset provided has 1,200 orders but 1,189 unique customers -- almost
every customer placed exactly one order, so classic multi-order RFM
(Recency/Frequency/Monetary) segmentation isn't meaningful here (Frequency
would be ~1 for nearly everyone). Instead we segment at the ORDER level,
treating each order's behavioral + transactional signature (spend,
basket size, product category, payment method, marketing channel, coupon
usage, fulfillment outcome) as the unit of analysis. One-hot encoding the
categorical fields naturally expands the feature space to 20+ columns,
matching the brief's dimensionality-reduction requirement.

Pipeline (Scale -> Compress -> Cluster -> Translate):
1. SCALE   : StandardScaler on numeric features, OneHotEncoder on categoricals.
2. COMPRESS: PCA reduces the 20+ dimensional space to 2-3 principal components
             (targeting ~95% cumulative explained variance where feasible).
3. CLUSTER : K-Means, with the optimal K mathematically justified via the
             Elbow Method (WCSS) AND the Silhouette Score.
4. TRANSLATE: Cluster centroids are mapped back to human-readable feature
             averages and written up as actionable business personas.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42
DATA_PATH = "data/Dataset_for_Data_Analytics.csv"
OUT_DIR = "outputs"

sns.set_style("whitegrid")

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df["OrderMonth"] = df["Date"].dt.month
df["OrderDayOfWeek"] = df["Date"].dt.dayofweek
df["CouponCode"] = df["CouponCode"].fillna("NoCoupon")
df["UsedCoupon"] = (df["CouponCode"] != "NoCoupon").astype(int)
df["AvgItemPrice"] = df["TotalPrice"] / df["ItemsInCart"].replace(0, 1)

print(f"Loaded {len(df)} orders, {df['CustomerID'].nunique()} unique customers.")

# ---------------------------------------------------------------------------
# 2. FEATURE SET
# ---------------------------------------------------------------------------
numeric_features = ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice",
                     "AvgItemPrice", "OrderMonth", "OrderDayOfWeek", "UsedCoupon"]
categorical_features = ["Product", "PaymentMethod", "OrderStatus",
                         "CouponCode", "ReferralSource"]

X_raw = df[numeric_features + categorical_features].copy()

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

X_processed = preprocessor.fit_transform(X_raw)
feature_names = (numeric_features +
                  list(preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_features)))
n_features = X_processed.shape[1]
print(f"Feature space after scaling + one-hot encoding: {n_features} columns "
      f"(target: 20+, as required by the brief).")

# ---------------------------------------------------------------------------
# 3. PCA — COMPRESS THE FEATURE SPACE
# ---------------------------------------------------------------------------
pca_full = PCA(random_state=RANDOM_STATE).fit(X_processed)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n_components_95 = int(np.argmax(cum_var >= 0.95) + 1)
print(f"Components needed for >=95% cumulative variance: {n_components_95} "
      f"(out of {n_features})")

plt.figure(figsize=(7, 5))
plt.plot(range(1, len(cum_var) + 1), cum_var, marker="o", markersize=3)
plt.axhline(0.95, color="darkorange", linestyle="--", label="95% threshold")
plt.axvline(n_components_95, color="darkorange", linestyle=":", alpha=0.7)
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA — Cumulative Explained Variance")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pca_explained_variance.png", dpi=150)
plt.close()

# We use 2 components for visualization + clustering (matches the brief's
# "reduce into 2 or 3 dimensions" requirement and keeps cluster plots readable).
N_PCA_COMPONENTS = 2
pca = PCA(n_components=N_PCA_COMPONENTS, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_processed)
print(f"Variance explained by {N_PCA_COMPONENTS} components: "
      f"{pca.explained_variance_ratio_.sum()*100:.2f}%")

# ---------------------------------------------------------------------------
# 4. FIND OPTIMAL K — ELBOW METHOD + SILHOUETTE SCORE
# ---------------------------------------------------------------------------
K_RANGE = range(2, 11)
wcss = []
sil_scores = []

for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_pca)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca, labels))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(list(K_RANGE), wcss, marker="o", color="#2c3e50")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("WCSS (Within-Cluster Sum of Squares)")
axes[0].set_title("Elbow Method")

axes[1].plot(list(K_RANGE), sil_scores, marker="o", color="#c0392b")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_title("Silhouette Score by K")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/elbow_and_silhouette.png", dpi=150)
plt.close()

best_k_by_silhouette = list(K_RANGE)[int(np.argmax(sil_scores))]
wcss_pct_drop = [None] + [(wcss[i-1] - wcss[i]) / wcss[i-1] * 100 for i in range(1, len(wcss))]
print("\nK vs WCSS / Silhouette / %WCSS-drop:")
for k, w, s, d in zip(K_RANGE, wcss, sil_scores, wcss_pct_drop):
    d_str = f"{d:5.1f}%" if d is not None else "   -  "
    print(f"  K={k:2d} | WCSS={w:10.1f} | Silhouette={s:.4f} | drop={d_str}")
print(f"\nBest K by Silhouette Score alone: {best_k_by_silhouette} (score={max(sil_scores):.4f})")

# DECISION: K=2 edges out on Silhouette, but the gain over K=4 is marginal
# (0.392 vs 0.380) while K=2 collapses everything into one crude high/low
# split with almost no business texture. The Elbow curve's %WCSS-drop shows
# diminishing returns kick in right after K=4 (drops go from ~30% to ~17%),
# and K=4 still scores near-best on Silhouette. Both diagnostics jointly
# support K=4 as the more ACTIONABLE choice, matching the brief's goal of
# translating clusters into distinct business personas.
OPTIMAL_K = 4
print(f"Selected K={OPTIMAL_K} — best joint balance of Elbow inflection and "
      f"Silhouette Score (near-optimal at {sil_scores[list(K_RANGE).index(OPTIMAL_K)]:.4f}) "
      f"while yielding richer, more actionable segments than the marginally "
      f"higher-scoring K=2 split.")

# ---------------------------------------------------------------------------
# 5. FINAL K-MEANS FIT
# ---------------------------------------------------------------------------
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=RANDOM_STATE, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_pca)
final_silhouette = silhouette_score(X_pca, df["Cluster"])
print(f"\nFinal model: K-Means with K={OPTIMAL_K} | "
      f"Silhouette Score={final_silhouette:.4f}")

# PCA scatter plot of clusters
plt.figure(figsize=(8, 6))
palette = sns.color_palette("Set2", OPTIMAL_K)
for c in range(OPTIMAL_K):
    mask = df["Cluster"] == c
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], s=25, alpha=0.7,
                color=palette[c], label=f"Cluster {c}")
centers_pca = kmeans.cluster_centers_
plt.scatter(centers_pca[:, 0], centers_pca[:, 1], s=250, c="black",
            marker="X", label="Centroids")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title(f"Customer/Order Segments in PCA Space (K={OPTIMAL_K})")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pca_cluster_scatter.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# 6. TRANSLATE CLUSTERS INTO BUSINESS PERSONAS
# ---------------------------------------------------------------------------
persona_profile = df.groupby("Cluster").agg(
    Orders=("OrderID", "count"),
    Avg_TotalPrice=("TotalPrice", "mean"),
    Avg_Quantity=("Quantity", "mean"),
    Avg_ItemsInCart=("ItemsInCart", "mean"),
    Coupon_Usage_Rate=("UsedCoupon", "mean"),
    Top_Product=("Product", lambda s: s.mode()[0]),
    Top_PaymentMethod=("PaymentMethod", lambda s: s.mode()[0]),
    Top_ReferralSource=("ReferralSource", lambda s: s.mode()[0]),
    Cancelled_or_Returned_Rate=("OrderStatus",
                                 lambda s: s.isin(["Cancelled", "Returned"]).mean()),
).round(2)

persona_profile.to_csv(f"{OUT_DIR}/cluster_personas.csv")
print("\n===== CLUSTER PERSONA PROFILES =====")
print(persona_profile.to_string())

df[["OrderID", "CustomerID", "Cluster"]].to_csv(
    f"{OUT_DIR}/order_cluster_assignments.csv", index=False)

print("\nOutputs saved to:", OUT_DIR)
