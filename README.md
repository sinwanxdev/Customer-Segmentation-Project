# Customer Segmentation Project

Customer segmentation pipeline using K-Means clustering (`scikit-learn`) to group customers by purchasing behaviour and demographics, profile each segment, and generate visual summaries.

## Overview

The project consists of two standalone Python scripts and the generated dataset, clustering outputs, and charts:

1. **`generate_data.py`** generates a seeded synthetic dataset (`customers.csv`) with 2,000 customers drawn from five underlying behavioural profiles.
2. **`segmentation.py`** checks data quality, scales 8 numeric features (with a `log1p` transform on `total_spend`), evaluates `k = 2..9` using inertia and silhouette score, fits K-Means with the highest silhouette score in `k = 4..6`, assigns business-readable segment names, saves CSV outputs, and exports five PNG charts.

## Features

- Synthetic customer dataset generation with demographics (`age`, `annual_income`, `gender`, `city_tier`) and behaviour (`total_orders`, `avg_order_value`, `recency_days`, `online_share`, `discount_usage`, `preferred_category`, `total_spend`).
- Basic data integrity checks (missing value count and duplicate `customer_id` count).
- Feature preprocessing with `np.log1p` on `total_spend` and `StandardScaler`.
- Automated cluster count selection via elbow method (inertia) and silhouette score, selecting the best `k` in the range `4`–`6`.
- K-Means clustering (`n_init=20`, `random_state=42`) with relative rank-based segment naming (`High-Value Loyalists`, `Dormant / At-Risk`, `Young Deal-Hunters`, `Steady Mid-Value`).
- Export of customer-level assignments (`customers_segmented.csv`) and cluster-level summaries (`segment_profiles.csv`).
- Five Matplotlib/Seaborn charts saved as PNG files.

## Tech Stack

- **Language:** Python
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`
- **Visualisation:** `matplotlib`, `seaborn`

## Prerequisites

- Python 3 (with `pip`)

## Installation

```bash
git clone https://github.com/sinwanxdev/Customer-Segmentation-Project.git
cd Customer-Segmentation-Project
pip install -r requirements.txt
```

## Usage

Run the clustering pipeline on the included `customers.csv`:

```bash
python segmentation.py
```

To regenerate the synthetic dataset first (overwrites `customers.csv`):

```bash
python generate_data.py
python segmentation.py
```

### Using Custom Data

Replace `customers.csv` with your own CSV keeping the required columns used by `segmentation.py`:

- **Clustering features:** `age`, `annual_income`, `total_orders`, `avg_order_value`, `recency_days`, `total_spend`, `online_share`, `discount_usage`
- **Identifier & grouping columns:** `customer_id`, `preferred_category`

If your column names differ, update the `features` list and column references in `segmentation.py`.

## Configuration

There are no environment variables or external configuration files. Parameters are defined directly in the scripts:

- `generate_data.py`: random seed (`np.random.default_rng(7)`), sample size (`2000`), and profile distributions.
- `segmentation.py`: candidate cluster range (`ks = range(2, 10)`), selectable range (`4 <= k <= 6`), `random_state=42`, `n_init=10` (selection) and `n_init=20` (final fit).

## Segmentation Results

Summary from the committed [`segment_profiles.csv`](segment_profiles.csv) (`k = 4`, 2,000 customers):

| Cluster | Segment | Customers | Share | Revenue Share | Avg Age | Avg Orders | Avg Order Value (₹) | Avg Recency (days) | Avg Lifetime Spend (₹) | Online Share | Discount Usage | Top Category |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **High-Value Loyalists** | 400 | 20.0% | 68.7% | 37.8 | 28.2 | 2,624.26 | 12.3 | 73,938.87 | 0.65 | 0.27 | Electronics |
| 0 | **Young Deal-Hunters** | 465 | 23.2% | 13.4% | 24.2 | 13.6 | 913.98 | 26.8 | 12,420.33 | 0.80 | 0.68 | Clothing |
| 3 | **Steady Mid-Value** | 808 | 40.4% | 13.4% | 46.4 | 6.0 | 1,234.54 | 81.4 | 7,166.66 | 0.37 | 0.31 | Groceries |
| 2 | **Dormant / At-Risk** | 327 | 16.4% | 4.5% | 34.5 | 3.2 | 1,846.17 | 154.3 | 5,867.35 | 0.60 | 0.19 | Electronics |

20.0% of customers (`High-Value Loyalists`) account for 68.7% of total spend in this synthetic dataset.

## Visualisations

### Choosing k (Elbow & Silhouette)
![Elbow Method and Silhouette Score](01_choose_k.png)

### Customer Segments (PCA)
![Customer Segments PCA Scatter Plot](02_segments_pca.png)

### Segment Characteristics
![Segment Characteristics Box Plots](03_segment_characteristics.png)

### Segment Profile Heatmap
![Segment Profile Z-Score Heatmap](04_segment_heatmap.png)

### Revenue Share & Category Mix
![Share of Customers vs Revenue and Category Mix](05_value_and_categories.png)

## Project Structure

```text
.
├── generate_data.py                # Generates synthetic customers.csv
├── segmentation.py                 # Clustering, profiling, and chart generation
├── requirements.txt                # Python dependencies
├── customers.csv                   # Synthetic input dataset (2,000 rows)
├── customers_segmented.csv         # Customers with cluster and segment labels
├── segment_profiles.csv            # Per-segment summary metrics
├── 01_choose_k.png                 # Elbow method & silhouette score plot
├── 02_segments_pca.png             # 2D PCA projection of segments
├── 03_segment_characteristics.png  # Feature distribution box plots by segment
├── 04_segment_heatmap.png          # Z-score heatmap of segment profiles
├── 05_value_and_categories.png     # Revenue share & preferred category mix
├── .gitignore
├── LICENSE                         # MIT License
└── README.md
```

## Testing & Build

This repository contains standalone Python analysis scripts with no build step, package configuration, automated test suite, or CI workflow.

## Limitations

- The included dataset (`customers.csv`) is synthetically generated using seeded random distributions in `generate_data.py` rather than real customer transactions.
- Segment naming is rule-based on relative cluster means, so labels assume distinct high-spend, high-recency, and high-discount clusters.
- The script reads and writes files in the current working directory using relative paths.
- Dependencies in `requirements.txt` are unpinned.

## Contributing

Issues and pull requests are welcome. Please keep changes focused and update documentation if outputs or script interfaces change.

## License

This project is licensed under the [MIT License](LICENSE).
