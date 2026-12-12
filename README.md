# Retail Order Segmentation (PCA + K-Means)

Unsupervised clustering pipeline that segments retail orders into behavioral personas using feature scaling, PCA dimensionality reduction, and K-Means clustering.

## Overview

Because `Dataset_for_Data_Analytics.csv` contains 1,200 orders across 1,189 unique customers (mostly single-order buyers), traditional customer-level RFM frequency provides minimal separation. Instead, segmentation is performed at the order level across spend, basket size, product category, payment method, referral channel, and coupon usage.

## Pipeline

1. **Feature Engineering & Scaling:** `StandardScaler` on numeric metrics and `OneHotEncoder` on categorical attributes (34 total features).
2. **Dimensionality Reduction:** PCA retains 95% variance at ~23 components; 2 principal components (36.5% variance) are used for visualization and clustering.
3. **Clustering:** K-Means evaluated across `K=2..10` using WCSS (Elbow Method) and Silhouette Score. `K=4` (Silhouette `0.380`) is selected for distinct, actionable segments.

## Cluster Personas (`K=4`)

| Cluster | Orders | Avg Spend | Avg Qty | Avg Items in Cart | Coupon Use | Top Product | Top Payment | Top Channel | Cancel/Return Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :---: |
| 0 — Budget Browsers | 353 | $333 | 1.7 | 4.2 | 76% | Tablet | Debit Card | Email | 44% |
| 1 — Big-Ticket Buyers | 278 | $2,285 | 4.3 | 7.0 | 74% | Printer | Credit Card | Google | 42% |
| 2 — Cart-Loaders | 308 | $799 | 4.0 | 7.3 | 68% | Chair | Cash | Google | 38% |
| 3 — Focused Shoppers | 261 | $1,019 | 2.1 | 3.5 | 78% | Tablet | Online | Instagram | 41% |

### Plots

![Elbow and Silhouette Analysis](outputs/elbow_and_silhouette.png)

![PCA Cluster Scatter](outputs/pca_cluster_scatter.png)

## Project Structure

```text
customer_segmentation/
├── data/
│   └── Dataset_for_Data_Analytics.csv
├── outputs/
│   ├── cluster_personas.csv
│   ├── elbow_and_silhouette.png
│   ├── order_cluster_assignments.csv
│   ├── pca_cluster_scatter.png
│   └── pca_explained_variance.png
├── customer_segmentation.py
└── requirements.txt
```

## Running Locally

```bash
git clone https://github.com/WardaAhad/customer_segmentation.git
cd customer_segmentation
pip install -r requirements.txt
python customer_segmentation.py
```
