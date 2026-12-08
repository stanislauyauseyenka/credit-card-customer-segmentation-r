# Credit Card Customer Segmentation using PCA and Clustering (R)

An unsupervised machine learning and multivariate statistics project developed as my BSc Degree Thesis in **Economics and Statistics for Organizations** at the **University of Turin** (Department of Economics and Statistics "Cognetti de Martiis").

The project segments **8,950 credit card holders** into actionable behavioural profiles by combining **Principal Component Analysis (PCA)**, **Hierarchical Clustering (Ward's Method)**, and **K-Means Clustering**, validated through 30 internal statistical indices via the `NbClust` package in R.

---

## Business Problem

In retail banking, undifferentiated marketing strategies are costly and ineffective because cardholders exhibit sharply different spending habits, liquidity needs, and credit risk profiles. The goal of this analysis is to transform raw behavioural transaction data into clear, homogeneous customer segments that support:
* **Targeted marketing and cross-selling** (loyalty programmes, card upgrades, personal loans)
* **Customer reactivation** for dormant accounts
* **Credit risk mitigation** by isolating high-debt, cash-advance-dependent profiles

---

## Dataset

* **Source:** [Kaggle – Customer Credit Card Data](https://www.kaggle.com/datasets/fhabibimoghaddam/customer-credit-card-data)
* **Size:** 8,950 customer records across 18 variables (17 numeric behavioural features + `Cust_Id`)
* **Key Preprocessing Steps:**
  * Removed the non-informative identifier (`Cust_Id`)
  * Handled missing values in `Minimum_Payments` (313 NAs) and `Credit_Limit` (1 NA)
  * Standardised all 17 numeric variables (mean = 0, standard deviation = 1) to eliminate scale bias prior to PCA and Euclidean distance calculations

### Key Exploratory Findings
Correlation analysis revealed strong multicollinearity among raw features, confirming the need for dimensionality reduction before clustering:
* `Purchases` vs. `One_Off_Purchases`: **r = 0.92**
* `Purchases_Installments_Frequency` vs. `Purchases_Frequency`: **r = 0.86**
* `Cash_Advance_Trx` vs. `Cash_Advance_Frequency`: **r = 0.80**

---

## Methodology

A two-stage sequential multivariate pipeline was implemented in **R**:

### 1. Dimensionality Reduction via PCA
PCA was computed on the correlation matrix of the 17 standardised variables. Combining the **Kaiser criterion** (eigenvalue > 1) and the **Scree Plot**, **5 Principal Components** were retained, capturing **~70% of the total variance** while eliminating redundancy:

| Component | Std. Deviation | Variance Explained | Cumulative Variance | Behavioural Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **PC1** | 2.15 | 27% | 27% | Purchasing propensity (overall spending volume) |
| **PC2** | 1.86 | 20% | 48% | Cash liquidity need & indebtedness (`Cash_Advance`, `Balance`) |
| **PC3** | 1.22 | 9% | 56% | Payment mode (one-off vs. instalment purchases) |
| **PC4** | 1.13 | 7% | 64% | Account tenure & minimum-repayment tendency |
| **PC5** | 1.03 | 6% | 70% | Card usage frequency |

![PCA Biplot](images/pca_biplot.png)

### 2. Cluster Validation & Segmentation
* **Exploratory Hierarchical Clustering:** Applied Ward's linkage method with Euclidean distance on the 5 PCs; visual inspection of the dendrogram indicated a clear 4-cluster structure.
* **Statistical Validation (`NbClust`):** Tested $K \in [2, 10]$ simultaneously across 30 internal validation indices (including Silhouette, Dunn, and Gap statistics). Applying the majority rule, **$K = 4$** achieved the strongest consensus (**12 out of 26 valid indices, 46.2%**).
* **Final Partitioning:** Executed **K-Means clustering ($K = 4$)** on the 5 orthogonal principal components.

![K-Means 4 Clusters](images/clusters_pca_projection.png)

---

## Customer Profiles & Strategic Recommendations

Projecting the final K-Means labels back onto the original (unstandardised) KPIs revealed four distinct behavioural segments:

| Cluster | Segment Name | Customers (% Share) | Avg. Balance | Avg. Purchases | Avg. Cash Advance | Purchase Freq. | Avg. Credit Limit | Full Payment % |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | **High Spenders (VIP)** | 462 (5.2%) | 3,401.12 | 7,241.57 | 689.77 | 0.95 | 9,784.74 | 30% |
| **1** | **Cash Advance Users** | 1,238 (13.8%) | 4,465.37 | 462.69 | 4,446.82 | 0.27 | 7,309.05 | 4% |
| **3** | **Installment / Regular Buyers** | 3,265 (36.5%) | 889.77 | 1,210.19 | 209.71 | 0.89 | 4,075.99 | 26% |
| **2** | **Inactive / Dormant Customers** | 3,985 (44.5%) | 1,003.14 | 278.30 | 565.21 | 0.18 | 3,349.57 | 8% |

![Cluster KPI Profiles](images/cluster_profiles.png)

### Actionable Business Recommendations
1. **High Spenders (Cluster 4 – Highest Value, Low Risk):** Retain and reward via cashback, bonus points, and upgrades to premium card tiers aligned with their high one-off and instalment spending.
2. **Cash Advance Users (Cluster 1 – High Credit Risk):** Using the card primarily as a short-term loan (cash advances ~10x higher than purchases, highest average balance, lowest full-payment rate). Offer structured personal loan products to manage exposure; consider credit limit adjustments strictly for clients with strong credit risk scores.
3. **Installment / Regular Buyers (Cluster 3 – Core Reliable Base):** Low balance, minimal cash advances, and high purchase frequency (0.89). Target with tailored spending promotions to increase average ticket size and share of wallet.
4. **Inactive Customers (Cluster 2 – Largest Reactivation Pool):** Nearly 45% of the portfolio with minimal activity. Launch targeted reactivation incentives and balance-transfer offers to win back customers who may be actively using competitor cards.

---

## Tech Stack

* **Language:** R
* **Packages:** `tidyverse` (`dplyr`, `ggplot2`, `tidyr`), `factoextra`, `NbClust`, `cluster`, `corrplot`, `reshape2`, `skimr`

---

## Repository Structure

* `scripts/customer_segmentation_pca_kmeans.R` – Clean, reproducible R pipeline covering preprocessing, EDA, PCA, Ward's hierarchical clustering, `NbClust` validation, K-Means, and KPI profiling.
* `images/` – Key visualisations generated from the analysis.
* `docs/Thesis_Italian.pdf` – Original BSc thesis document (in Italian).

---

## Future Improvements

* Enrich behavioural transaction data with socio-demographic variables and cross-product banking indicators.
* Benchmark alternative clustering algorithms such as **Fuzzy C-Means** (to capture overlapping customer behaviours) and **DBSCAN** (to detect non-spherical clusters and isolate outliers).

---

## Author

**Stanislau Yauseyenka** – MSc Data Analytics Student (National College of Ireland) | BSc Economics & Statistics (University of Turin)  
[LinkedIn](https://www.linkedin.com/in/stanislau-yauseyenka-data)
