# 🏠 Airbnb NYC: Data Cleaning, Market Segmentation and Price Modeling

End-to-end analysis of **48,895 Airbnb listings in New York City**: data quality checks, customer-facing market segmentation with **K-Means**, and price prediction with **linear regression**.

<p align="center">
  <img src="images/clusters.png" width="90%"/>
</p>

---

## 🔎 Key findings

**K-Means found 4 clear market segments** (k = 4, silhouette score 0.45):

| Segment | Avg. price | Reviews | Availability (days/yr) | Profile |
|---|---|---|---|---|
| 🏡 Occasional hosts | $114 | 11 | 30 | Rented only part of the year, likely the host's own home |
| ⭐ Popular listings | $119 | 146 | 176 | Affordable, high turnover, strong review history |
| 📅 Long-stay rentals | $128 | 16 | 292 | Almost always available, longer minimum stays (~15 nights) |
| 💎 Premium | $460 | 13 | 156 | High-end properties, ~4× the price of other segments |

- Clusters were **stable across random seeds** (mean Adjusted Rand Index 0.87)
- `price` is heavily skewed: mean $152 but max $10,000, so extreme outliers were removed before clustering

**Price regression:**

| Model | Features | MAE | R² |
|---|---|---|---|
| Linear Regression | `minimum_nights` only | $89 | 0.001 |
| Linear Regression | + reviews, availability, room type, borough | **$71** | **0.116** |

Minimum nights alone explains almost nothing about price. Adding **room type and borough** cut the average error by ~20%, confirming that **location and property type drive price** far more than booking rules. The low R² shows that a linear model can't capture NYC pricing, which points to the next steps below.

---

## 📁 Project structure

```
├── data/
│   └── AB_NYC_2019.csv              # Raw dataset
├── notebooks/
│   ├── 01_data_cleaning_eda.ipynb   # Data quality, missing values, duplicates, distributions
│   ├── 02_kmeans_clustering.ipynb   # Feature selection, scaling, elbow + silhouette, segment profiles, stability
│   └── 03_price_regression.ipynb    # Baseline and multi-feature linear regression
├── images/                          # Charts used in this README
└── requirements.txt
```

## 🛠️ Approach

1. **Cleaning and EDA**: data types, descriptive stats, missing values (`reviews_per_month`, `last_review`), duplicate check, outlier inspection
2. **Clustering**: selected `price`, `minimum_nights`, `number_of_reviews` and `availability_365`, removed extreme outliers, standardized with `StandardScaler`, chose k with the **elbow method + silhouette score**, then profiled each segment and tested stability across seeds
3. **Regression**: started from a single-feature baseline, then added numeric and one-hot encoded categorical features (`room_type`, `neighbourhood_group`), evaluated with MSE, RMSE, MAE and R² on an 80/20 split

<p align="center">
  <img src="images/elbow_method.png" width="45%"/>
  <img src="images/silhouette_score.png" width="45%"/>
</p>

## 🚀 How to run

```bash
git clone https://github.com/ajprm/airbnb-data-analysis.git
cd airbnb-data-analysis
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order (`01` → `02` → `03`). The dataset is already in `data/`.

## 🔭 Next steps

- Predict **log(price)** to handle the skewed distribution
- Try tree-based models (Random Forest, XGBoost) and add `neighbourhood`, latitude and longitude
- Serve the model through an API or an interactive dashboard

## 🧰 Stack

Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

---

📊 Dataset: [New York City Airbnb Open Data (Kaggle)](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
