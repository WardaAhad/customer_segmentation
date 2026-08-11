# Project 3 — Unsupervised Learning: Retail Order Segmentation

DecodeLabs Data Science Industrial Training Kit | Batch 2026

## Goal
Use distance-based clustering to discover hidden groupings in unlabeled
retail order data, apply PCA for dimensionality reduction, mathematically
justify the number of clusters, and translate the result into actionable
business personas.

## ⚠️ A note on granularity
`Dataset_for_Data_Analytics.csv` has 1,200 orders but **1,189 unique
customers** — almost every customer placed exactly one order. Classic
multi-order RFM (Recency/Frequency/Monetary) segmentation isn't meaningful
here since "Frequency" would be ~1 for nearly everyone. Instead, this
project segments at the **order level**, treating each order's full
behavioral signature (spend, basket size, product, payment method,
marketing channel, coupon usage, fulfillment outcome) as the unit of
analysis.

## Pipeline (Scale → Compress → Cluster → Translate)
1. **Scale** — `StandardScaler` on numeric features (Quantity, UnitPrice,
   ItemsInCart, TotalPrice, AvgItemPrice, order month/day-of-week, coupon
   usage flag), `OneHotEncoder` on categoricals (Product, PaymentMethod,
   OrderStatus, CouponCode, ReferralSource). This expands the feature space
   to **34 columns** (satisfying the brief's "20+ columns" requirement).
2. **Compress** — PCA. Full PCA shows ~23 components are needed for 95%
   cumulative variance (see `outputs/pca_explained_variance.png`); for
   visualization and clustering we reduce to **2 principal components**
   (36.5% variance retained), matching the brief's "2 or 3 dimensions" spec.
3. **Cluster** — K-Means, with K chosen using both the **Elbow Method**
   (WCSS across K=2..10) and the **Silhouette Score**. K=2 technically
   scores marginally higher on Silhouette (0.392 vs 0.380), but the WCSS
   %-drop shows diminishing returns kick in right after K=4, and K=4 keeps
   a near-optimal Silhouette Score while producing far more actionable,
   textured segments than a crude 2-way split — so **K=4** is selected.
4. **Translate** — cluster centroids are aggregated back into human-readable
   averages and written up as business personas below.

## Results — Cluster Personas (K=4, Silhouette = 0.380)

| Cluster | Orders | Avg Spend | Avg Qty | Avg Items in Cart | Coupon Use | Top Product | Top Payment | Top Channel | Cancel/Return Rate |
|---|---|---|---|---|---|---|---|---|---|
| 0 — Budget Browsers | 353 | $333 | 1.7 | 4.2 | 76% | Tablet | Debit Card | Email | 44% |
| 1 — Big-Ticket Buyers | 278 | $2,285 | 4.3 | 7.0 | 74% | Printer | Credit Card | Google | 42% |
| 2 — Cart-Loaders | 308 | $799 | 4.0 | 7.3 | 68% | Chair | Cash | Google | 38% |
| 3 — Focused Shoppers | 261 | $1,019 | 2.1 | 3.5 | 78% | Tablet | Online | Instagram | 41% |

**Suggested actions:**
- **Budget Browsers** — small, low-value orders; target with bundle deals /
  free-shipping thresholds to lift average order value.
- **Big-Ticket Buyers** — highest spend and quantity; prioritize for premium
  support, extended warranties, loyalty perks.
- **Cart-Loaders** — largest baskets relative to spend; good candidates for
  cross-sell and "frequently bought together" prompts.
- **Focused Shoppers** — few items but solid spend, high coupon reliance;
  responsive to targeted promo codes and retargeting via Instagram.

## How to run
```bash
pip install -r requirements.txt
python customer_segmentation.py
```
Outputs (elbow/silhouette plots, PCA variance plot, cluster scatter,
persona table, per-order cluster assignments) are written to `outputs/`.

## Key skills demonstrated
Dimensionality reduction (PCA), K-Means clustering, Elbow Method, Silhouette
Score, distance metrics, translating unsupervised output into business
intelligence.

## Repo structure
```
project3_customer_segmentation/
├── data/
│   └── Dataset_for_Data_Analytics.csv
├── customer_segmentation.py
├── requirements.txt
├── outputs/          # elbow/silhouette plots, PCA scatter, personas
└── README.md
```

## Pushing to GitHub
```bash
git init
git add .
git commit -m "Project 3: Retail Order Segmentation pipeline"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

## Contact
📞 +91 9236011887 · ✉️ decodelabs.tech@gmail.com · 🌎 www.decodelabs.tech
📍 Greater Lucknow, India
