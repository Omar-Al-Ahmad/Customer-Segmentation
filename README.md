# Customer Segmentation — Unsupervised Learning Capstone

Author: Omar Alahmad

## Project Overview

This capstone project applies unsupervised machine learning to segment customers of a UK-based online retailer using their transaction history. The goal is to discover natural customer groups (high-value loyalists, at-risk/churning customers, new/promising buyers, etc.) from behavior alone — there is no labeled "customer type" column — so the business can target marketing, retention, and product-bundling strategies more effectively. The analysis also extends into market basket analysis and a simple product recommendation approach built on the cleaned transaction data.

**Business questions addressed:**

1. What different types of customers exist?
2. Which customers are most valuable?
3. Which customers may need retention campaigns?
4. Which products are frequently purchased together?
5. Which products can be recommended to a given customer?
6. What marketing actions should follow from these findings?

## Dataset

**File:** `Customer_Segmentation/online_retail.csv`

A transactional dataset ("Online Retail") from a UK-based, non-store online retailer, covering all purchases between **2010-12-01 and 2011-12-09**.

| Property                        | Value   |
| ------------------------------- | ------- |
| Rows                            | 541,909 |
| Columns                         | 8       |
| Unique customers (`CustomerID`) | 4,372   |
| Unique products (`StockCode`)   | 4,070   |
| Countries represented           | 38      |
| Rows missing `CustomerID`       | 135,080 |
| Duplicate rows                  | 5,268   |

**Columns:**

| Column        | Type     | Description                                                           |
| ------------- | -------- | --------------------------------------------------------------------- |
| `InvoiceNo`   | string   | Invoice number; invoices starting with "C" indicate a cancellation    |
| `StockCode`   | string   | Product/item code                                                     |
| `Description` | string   | Product name                                                          |
| `Quantity`    | int      | Units purchased per line item                                         |
| `InvoiceDate` | datetime | Date and time of the transaction                                      |
| `UnitPrice`   | float    | Price per unit (GBP)                                                  |
| `CustomerID`  | float    | Unique customer identifier (missing for guest/unidentified purchases) |
| `Country`     | string   | Customer's country                                                    |

## Workflow

The notebook (`OmarAlahmad_Unsupervised_Capstone.ipynb`) follows a full analysis pipeline:

1. **Business understanding** — framing the problem as unsupervised (no target label exists for customer type) and defining what decisions the analysis should support.
2. **Data exploration** — shape, missing values, duplicates, cardinality of customers/products/countries, and summary statistics.
3. **Initial visualization** — distribution of purchase values, top-selling products, and customer counts by country.
4. **Data cleaning** — drop duplicates and rows with missing `CustomerID`; remove cancelled orders (`InvoiceNo` starting with "C") and invalid rows (non-positive `Quantity` or `UnitPrice`); derive `TotalPrice = Quantity × UnitPrice`.
   - Result: 541,909 → **392,692 rows**, **4,338 customers**, **18,532 invoices**.
5. **RFM feature engineering** — per customer, compute:
   - **Recency**: days since the last purchase (relative to a snapshot date one day after the last transaction)
   - **Frequency**: number of distinct invoices
   - **Monetary**: total spend
6. **Preprocessing** — log-transform (`np.log1p`) the RFM features to reduce skew, then scale with `StandardScaler`.
7. **Cluster selection** — fit K-Means for K = 2–8 and compare inertia and silhouette score to choose the number of clusters.
8. **Segmentation** — fit K-Means with K = 4, profile each cluster's average Recency/Frequency/Monetary, and assign human-readable personas.
9. **Dimensionality reduction & visualization** — project the scaled RFM features to 2D with PCA and plot the customer segments.
10. **Market basket analysis** — build a one-hot invoice × product basket matrix, mine frequent itemsets with **Apriori**, and generate association rules (support/confidence/lift).
11. **Business interpretation** — translate the association rules into concrete actions (bundling, "customers also bought," cross-sell offers).
12. **Product recommendation** — for a given customer, recommend top-selling products they haven't already purchased; also outlines a cold-start strategy (best-sellers/trending items) for new customers and evaluation metrics (click-through, purchase, conversion rate).

## Techniques Used

- **Language/Environment:** Python, Jupyter Notebook
- **Data manipulation:** pandas, NumPy
- **Visualization:** matplotlib
- **Preprocessing:** scikit-learn (`StandardScaler`), log transform (`np.log1p`)
- **Clustering:** K-Means (`sklearn.cluster.KMeans`)
- **Model selection:** Elbow method (inertia), silhouette score
- **Dimensionality reduction:** PCA (`sklearn.decomposition.PCA`)
- **Association rule mining:** Apriori algorithm, association rules (`mlxtend.frequent_patterns`)
- **Recommendation:** popularity-based filtering (non-personalized fallback for cold start)

## Key Results

**Cluster selection:** Silhouette score peaks at K = 2 (0.43) but drops off quickly; K = 4 was chosen as the best trade-off between cohesion and giving the business enough actionable segments to design different strategies around.

**Customer segments (K = 4, K-Means on log-scaled RFM features):**

| Cluster | Persona         | Customers | Avg. Recency (days) | Avg. Frequency (orders) | Avg. Monetary (£) |
| ------- | --------------- | --------- | ------------------- | ----------------------- | ----------------- |
| 0       | Champions       | 713       | 12.2                | 13.8                    | 8,088.02          |
| 1       | At-Risk         | 1,622     | 181.5               | 1.3                     | 341.00            |
| 2       | New / Promising | 837       | 17.7                | 2.2                     | 557.32            |
| 3       | Loyal / Regular | 1,166     | 71.6                | 4.1                     | 1,801.78          |

- PCA reduced the 3 RFM dimensions to 2 components while retaining **~93.9%** of the variance, enabling a clear 2D visualization of the four segments.
- **Champions** (16% of customers) are the most recent, most frequent, and highest-spending group — prime targets for loyalty/VIP programs.
- **At-Risk** (37% of customers) haven't purchased in ~6 months and buy rarely — a clear target for win-back/retention campaigns.
- **Market basket analysis** surfaced strong cross-sell relationships, most notably among the "Regency Teacup and Saucer" product line (confidence up to ~0.89, lift > 1), supporting bundling and "customers also bought" recommendations.
- A simple popularity-based recommender (excluding items a customer already bought) provides a working baseline and a documented cold-start strategy (best-sellers/trending items) for new customers, with success measurable via click-through, purchase, and conversion rate.

## How to Run

1. Clone the repository and open a terminal in the project root.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install pandas numpy matplotlib scikit-learn mlxtend jupyter
   ```
4. Launch Jupyter and open the notebook:
   ```powershell
   jupyter notebook "Customer_Segmentation/OmarAlahmad_Unsupervised_Capstone.ipynb"
   ```
5. Run the cells in order — the notebook reads `online_retail.csv` directly from the `Customer_Segmentation/` folder.

## Project Structure

```
Customer Segmentation/
├── README.md
└── Customer_Segmentation/
    ├── OmarAlahmad_Unsupervised_Capstone.ipynb   # Main analysis notebook
    └── online_retail.csv                          # Raw transactional dataset
```
