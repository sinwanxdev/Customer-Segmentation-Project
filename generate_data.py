"""Generates a synthetic customer dataset (customers.csv) with behaviour + demographics."""
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
# (share, age mean/sd, income mean/sd (INR/yr), orders mean, aov mean, recency mean, online share, discount share, pref categories)
profiles = [
    (.22, 24, 3, 350000, 90000, 14, 900, 25, .85, .70, ["Clothing", "Electronics", "Sports"]),     # young deal-hunters
    (.20, 38, 5, 1400000, 250000, 28, 2600, 12, .70, .25, ["Electronics", "Furniture", "Clothing"]), # affluent loyalists
    (.28, 41, 8, 700000, 150000, 7, 1100, 70, .45, .35, ["Groceries", "Clothing", "Sports"]),      # regular mid-value, lapsing
    (.15, 55, 6, 1000000, 200000, 4, 1500, 120, .30, .20, ["Furniture", "Groceries", "Electronics"]),# at-risk older
    (.15, 33, 4, 1100000, 220000, 3, 1900, 150, .65, .15, ["Electronics", "Furniture", "Sports"]),  # dormant
]
rows = []
for share, am, asd, im, isd, om, aov, rec, onl, dsc, cats in profiles:
    n = int(2000 * share)
    age = rng.normal(am, asd, n).clip(18, 75)
    income = rng.normal(im, isd, n).clip(150000)
    orders = rng.poisson(om, n).clip(1)
    avg_order = rng.normal(aov, aov * .2, n).clip(250)
    recency = rng.gamma(2.2, rec / 2.2, n).clip(1, 700)
    online = rng.beta(onl * 8, (1 - onl) * 8 + .5, n)
    discount = rng.beta(dsc * 8 + .5, (1 - dsc) * 8 + .5, n)
    pref = rng.choice(cats, n, p=[.6, .25, .15])
    for i in range(n):
        rows.append((age[i], income[i], orders[i], avg_order[i], recency[i], online[i], discount[i], pref[i]))
df = pd.DataFrame(rows, columns=["age", "annual_income", "total_orders", "avg_order_value", "recency_days", "online_share", "discount_usage", "preferred_category"])
df["gender"] = rng.choice(["Female", "Male", "Other"], len(df), p=[.48, .49, .03])
df["city_tier"] = rng.choice(["Tier 1", "Tier 2", "Tier 3"], len(df), p=[.45, .35, .20])
df["total_spend"] = (df.total_orders * df.avg_order_value).round(2)
for c in ("age",): df[c] = df[c].round().astype(int)
for c in ("annual_income", "avg_order_value", "recency_days"): df[c] = df[c].round(0)
for c in ("online_share", "discount_usage"): df[c] = df[c].round(3)
df = df.sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "customer_id", [f"CUST{10000+i}" for i in range(len(df))])
df.to_csv("customers.csv", index=False); print(df.shape)
