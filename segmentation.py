"""Customer Segmentation with K-Means (scikit-learn): preprocessing, choosing k, profiling, visualising."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sns.set_theme(style="whitegrid")
df = pd.read_csv("customers.csv")
print("Missing values:", int(df.isna().sum().sum()), "| duplicates:", int(df.customer_id.duplicated().sum()))

# ---- 1. Features: behaviour (RFM-style) + demographics ----
features = ["age", "annual_income", "total_orders", "avg_order_value", "recency_days", "total_spend", "online_share", "discount_usage"]
X = df[features].copy()
X["total_spend"] = np.log1p(X["total_spend"])          # reduce skew
Xs = StandardScaler().fit_transform(X)

# ---- 2. Choose k (elbow + silhouette) ----
ks = range(2, 10); inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=42).fit(Xs)
    inertia.append(km.inertia_); sil.append(silhouette_score(Xs, km.labels_))
# k=2-3 is too coarse for targeted marketing, so pick the best silhouette within a business-usable range (4-6)
usable = [k for k in ks if 4 <= k <= 6]
best_k = max(usable, key=lambda k: sil[list(ks).index(k)])
print("Silhouette by k:", dict(zip(ks, np.round(sil, 3))), "-> chosen k =", best_k)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(ks, inertia, "o-"); ax[0].set_title("Elbow Method (Inertia)"); ax[0].set_xlabel("k")
ax[1].plot(ks, sil, "o-", color="green"); ax[1].axvline(best_k, ls="--", color="red"); ax[1].set_title("Silhouette Score"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig("01_choose_k.png", dpi=130); plt.close()

# ---- 3. Final model ----
km = KMeans(best_k, n_init=20, random_state=42).fit(Xs)
df["cluster"] = km.labels_

# ---- 4. Profile and name segments ----
prof = df.groupby("cluster")[features].mean()
prof["customers"] = df.cluster.value_counts().sort_index()
prof["share_%"] = (prof.customers / len(df) * 100).round(1)
prof["revenue_share_%"] = (df.groupby("cluster").total_spend.sum() / df.total_spend.sum() * 100).round(1)
prof["top_category"] = df.groupby("cluster").preferred_category.agg(lambda s: s.value_counts().idxmax())

# Name segments by their rank relative to the other clusters (each name used once)
names = {}
names[prof.total_spend.idxmax()] = "High-Value Loyalists"
rest = prof.drop(index=list(names))
names[rest.recency_days.idxmax()] = "Dormant / At-Risk"
rest = prof.drop(index=list(names))
if len(rest):
    names[(rest.discount_usage - rest.age / 100).idxmax()] = "Young Deal-Hunters"
rest = prof.drop(index=list(names))
for j, i in enumerate(rest.index): names[i] = "Steady Mid-Value" + (f" {j+1}" if len(rest) > 1 else "")
prof["segment_name"] = pd.Series(names)
df["segment"] = df.cluster.map(prof.segment_name)
prof.round(2).to_csv("segment_profiles.csv")
df.to_csv("customers_segmented.csv", index=False)
print(prof.round(1).to_string())

# ---- 5. Visuals ----
order = prof.sort_values("total_spend", ascending=False).segment_name.tolist()
pal = dict(zip(order, sns.color_palette("Set2", len(order))))
pca = PCA(2).fit(Xs); P = pca.transform(Xs)
plt.figure(figsize=(8, 6)); sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=df.segment, palette=pal, s=22, alpha=.8)
plt.title(f"Customer Segments (PCA, {pca.explained_variance_ratio_.sum()*100:.0f}% variance explained)"); plt.xlabel("PC1"); plt.ylabel("PC2")
plt.tight_layout(); plt.savefig("02_segments_pca.png", dpi=130); plt.close()

fig, axs = plt.subplots(2, 3, figsize=(16, 9))
for ax, (col, t) in zip(axs.flat, [("recency_days", "Recency (days since last order)"), ("total_orders", "Orders"), ("avg_order_value", "Avg Order Value (₹)"),
                                    ("total_spend", "Lifetime Spend (₹)"), ("discount_usage", "Discount Usage"), ("age", "Age")]):
    sns.boxplot(data=df, x="segment", y=col, order=order, palette=pal, ax=ax, hue="segment", legend=False); ax.set_title(t); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=20, labelsize=8)
plt.tight_layout(); plt.savefig("03_segment_characteristics.png", dpi=130); plt.close()

z = (prof[features] - prof[features].mean()) / prof[features].std(ddof=0)
z.index = prof.segment_name
plt.figure(figsize=(10, 4.5)); sns.heatmap(z, annot=True, fmt=".1f", cmap="RdYlBu_r", center=0); plt.title("Segment profile (z-score vs. average customer)"); plt.tight_layout(); plt.savefig("04_segment_heatmap.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
prof.set_index("segment_name")[["share_%", "revenue_share_%"]].loc[order].plot.bar(ax=ax[0], color=["#8da0cb", "#fc8d62"]); ax[0].set_title("Share of customers vs. share of revenue"); ax[0].set_xlabel(""); ax[0].tick_params(axis="x", rotation=20)
pd.crosstab(df.segment, df.preferred_category, normalize="index").loc[order].mul(100).plot.bar(stacked=True, ax=ax[1], colormap="Set3"); ax[1].set_title("Preferred category mix (%)"); ax[1].set_xlabel(""); ax[1].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig("05_value_and_categories.png", dpi=130); plt.close()
print("Saved outputs.")
