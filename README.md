# Stratify

### Download the Dataset from here: https://drive.google.com/drive/folders/1E_cZlEUkIiKbKxH_hV2goadK57uSczuW?usp=sharing

#  Customer Buying Patterns – Product Combination Analysis

This project performs **end-to-end customer purchase behavior analysis** using transactional order data.  
It uncovers **frequent product combinations**, **predicts next basket sizes**, and **segments customers** based on behavior.

---

##  Features

### 1. Product Co-Occurrence Analysis
- Builds a **pairwise co-occurrence table** of products bought together.
- Computes **Jaccard similarity** and product support counts.
- Saves: `product_pair_cooccurrence.csv`

### 2. Association Rule Mining
- Uses **Apriori algorithm** to find frequent itemsets.
- Extracts **association rules** with metrics:
  - Support  
  - Confidence  
  - Lift
- Saves:  
  - `frequent_itemsets.csv`  
  - `association_rules.csv`  
  - `rules_preview_top10.csv`

### 3. Association Rule Network Graph
- Visualizes top rules as a **directed graph** (`NetworkX + Matplotlib`).
- Edge width ∝ lift.
- Output: `association_rules_network.png`

### 4. Basket Size Prediction (Machine Learning)
- Engineers temporal and behavioral features per user.
- Trains a **Random Forest Regressor** to predict next basket size.
- Outputs:
  - Model performance metrics (MAE, R²)
  - `basket_feature_importances.csv`
  - `basket_model_report.txt`

### 5. Customer Segmentation (K-Means + PCA)
- Builds customer-level behavioral features:
  - Average basket size  
  - Number of orders  
  - Unique products bought  
  - Repeat-buy ratio  
  - Department preference proportions
- Segments customers using **K-Means clustering**.
- Visualizes segments in 2D via **PCA**.
- Outputs:
  - `customer_segments.csv`
  - `customer_segments_pca.png`

---

## 📁 Input Data Format

Place your CSVs under a directory, e.g., `ORDERS_DATA_DIR`:

