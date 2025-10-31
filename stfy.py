# Customer Buying Patterns – Product Combination Analysis
# -----------------------------------------------------
# What this script does (end-to-end):
# 1) Builds a co-occurrence (pairwise) table of products that appear together in the same order
# 2) Mines frequent itemsets and association rules (support, confidence, lift)
# 3) Visualizes association rules as a network graph (PNG)
# 4) Predicts next-order basket size (baseline + ML)
# 5) Segments customers by behavior (KMeans) and plots clusters (PNG)
#
# How to use:
# - Set DATA_DIR below to the folder containing your order CSVs:
#     - order_metadata.csv  (orders with order_id, user_id, order_number, order_dow, order_hour_of_day, days_since_prior_order, ...)
#     - order_items_prior.csv   (order_id, product_id, [optional: add_to_cart_order, reordered])
#     - order_items_train.csv   (same columns as prior)
#   (If your filenames are like Instacart—order_products_prior.csv / order_products_train.csv—this script auto-detects.)
# - (Optional) Provide product_catalog.csv, aisle_info.csv, department_info.csv (paths default to /mnt/data/* if available).
# - Install deps if needed:  pip install pandas numpy scikit-learn mlxtend networkx matplotlib
# - Run:  python basket_patterns_pipeline.py
# - Outputs are saved under OUTPUT_DIR.

import os
import sys
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

# Visualization / ML
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor

# Frequent itemsets & association rules
try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
except Exception as e:
    print("[WARN] mlxtend not available. Association rules will be skipped unless installed.\n",
          "Install with: pip install mlxtend")

# ------------------------------
# CONFIG
# ------------------------------
DATA_DIR = os.environ.get("ORDERS_DATA_DIR", "/Users/prashantgautam/Documents/TEST FILES/Python")  # change this to your folder path
OUTPUT_DIR = "./outputs"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# Performance / memory guards
TOP_N_FOR_MATRIX = 150        # limit to top-N products when building one-hot matrix for apriori
MIN_SUPPORT = 0.01           # tune as needed
MIN_CONFIDENCE = 0.25          # tune as needed
MAX_RULES_FOR_GRAPH = 30      # limit edges in rule graph to avoid clutter
N_CLUSTERS = 6                # for customer segmentation
RANDOM_STATE = 42

# Optional metadata (try default paths if present)
DEFAULT_PRODUCT_CATALOG = "/mnt/data/product_catalog.csv"
DEFAULT_AISLE_INFO = "/mnt/data/aisle_info.csv"
DEFAULT_DEPT_INFO = "/mnt/data/department_info.csv"

# ------------------------------
# Helpers
# ------------------------------

def find_file(candidates):
    """Return first existing file path from candidate list."""
    for p in candidates:
        if p and Path(p).exists():
            return p
    return None


def load_orders_and_items(data_dir: str):
    data_dir = Path(data_dir)
    # Try multiple common names
    orders_fp = find_file([
        data_dir / "order_metadata.csv",
        data_dir / "orders.csv",
    ])
    prior_fp = find_file([
        data_dir / "order_items_prior.csv",
        data_dir / "order_products_prior.csv",
    ])
    train_fp = find_file([
        data_dir / "order_items_train.csv",
        data_dir / "order_products_train.csv",
    ])

    if not orders_fp or not prior_fp:
        raise FileNotFoundError(
            f"Could not find required files in {data_dir}. Need at least order_metadata.csv and order_items_prior.csv.\n"
            f"Checked: orders={orders_fp}, prior={prior_fp}, train={train_fp}"
        )

    print(f"[INFO] Loading orders from: {orders_fp}")
    orders = pd.read_csv(orders_fp)

    print(f"[INFO] Loading prior items from: {prior_fp}")
    op_prior = pd.read_csv(prior_fp)

    op_train = pd.DataFrame()
    if train_fp:
        print(f"[INFO] Loading train items from: {train_fp}")
        op_train = pd.read_csv(train_fp)

    # Harmonize column names minimally
    # Expecting at least columns: order_id, product_id
    for df_name, df in [("orders", orders), ("op_prior", op_prior), ("op_train", op_train)]:
        for col in ["order_id", "product_id"]:
            if df_name != "orders" and col not in df.columns and len(df) > 0:
                raise ValueError(f"[{df_name}] missing required column: {col}")

    # Combine prior+train for co-occurrence and frequent-itemsets analysis
    items = op_prior
    if len(op_train) > 0:
        items = pd.concat([op_prior, op_train], ignore_index=True)

    return orders, items


def load_product_meta():
    prods_fp = find_file([DEFAULT_PRODUCT_CATALOG, Path(DATA_DIR) / "product_catalog.csv", Path("./") / "product_catalog.csv"])
    aisles_fp = find_file([DEFAULT_AISLE_INFO, Path(DATA_DIR) / "aisle_info.csv", Path("./") / "aisle_info.csv"])
    depts_fp = find_file([DEFAULT_DEPT_INFO, Path(DATA_DIR) / "department_info.csv", Path("./") / "department_info.csv"])

    products = pd.read_csv(prods_fp) if prods_fp else pd.DataFrame()
    aisles = pd.read_csv(aisles_fp) if aisles_fp else pd.DataFrame()
    depts = pd.read_csv(depts_fp) if depts_fp else pd.DataFrame()

    # expected: product_catalog has columns like product_id, product_name, aisle_id, department_id
    return products, aisles, depts


# ------------------------------
# 1) Co-occurrence Table (Pairwise)
# ------------------------------

def compute_cooccurrence(items: pd.DataFrame, products: pd.DataFrame, top_k=None):
    """
    Build a pairwise co-occurrence table: for each order, count unordered product pairs appearing together.
    Optionally restrict to top_k most frequent products to keep runtime/memory in check.
    Returns DataFrame with columns: prod_a, prod_b, count, jaccard, support_a, support_b.
    """
    print("[INFO] Computing co-occurrence pairs…")
    # Basic checks
    assert {"order_id", "product_id"}.issubset(items.columns)

    # Optionally limit to top-k frequent products
    if top_k:
        freq = items["product_id"].value_counts()
        keep_ids = set(freq.head(top_k).index)
        items = items[items["product_id"].isin(keep_ids)].copy()
        print(f"[INFO] Limited to top {top_k} products for co-occurrence matrix.")

    # Get baskets as unique product sets per order
    basket = items.groupby("order_id")["product_id"].apply(lambda s: sorted(set(s)))

    pair_counter = Counter()
    prod_support = Counter()  # count of orders containing product

    for prods in basket:
        for p in prods:
            prod_support[p] += 1
        for a, b in combinations(prods, 2):
            if a > b:
                a, b = b, a
            pair_counter[(a, b)] += 1

    rows = []
    for (a, b), cnt in pair_counter.items():
        sa, sb = prod_support[a], prod_support[b]
        # Jaccard based on order-level co-occurrence
        jacc = cnt / (sa + sb - cnt)
        rows.append((a, b, cnt, jacc, sa, sb))

    cooc = pd.DataFrame(rows, columns=["prod_a", "prod_b", "count", "jaccard", "support_a", "support_b"])\
            .sort_values(["count", "jaccard"], ascending=[False, False])

    # Attach product names if available
    if not products.empty and {"product_id", "product_name"}.issubset(products.columns):
        name_map = products.set_index("product_id")["product_name"].to_dict()
        cooc["prod_a_name"] = cooc["prod_a"].map(name_map)
        cooc["prod_b_name"] = cooc["prod_b"].map(name_map)

    out_fp = Path(OUTPUT_DIR) / "product_pair_cooccurrence.csv"
    cooc.to_csv(out_fp, index=False)
    print(f"[OK] Saved co-occurrence table -> {out_fp}")
    return cooc


# ------------------------------
# 2) Frequent Itemsets & Association Rules
# ------------------------------

def mine_association_rules(items: pd.DataFrame, products: pd.DataFrame,
                           top_n_for_matrix=TOP_N_FOR_MATRIX,
                           min_support=MIN_SUPPORT,
                           min_conf=MIN_CONFIDENCE):
    if 'apriori' not in globals():
        print("[WARN] mlxtend not installed. Skipping frequent itemsets.")
        return pd.DataFrame(), pd.DataFrame()

    print("[INFO] Mining frequent itemsets & rules…")

    # Limit to most frequent products before pivoting to avoid huge matrices
    freq = items["product_id"].value_counts()
    keep_ids = set(freq.head(top_n_for_matrix).index)
    items_small = items[items["product_id"].isin(keep_ids)].copy()

    # Create one-hot encoded basket matrix: orders x products
    print("[INFO] Building one-hot matrix…")
    basket = items_small.groupby("order_id")["product_id"].apply(lambda s: list(set(s)))

    # Using TransactionEncoder (memory efficient) instead of pivot
    te = TransactionEncoder()
    te_matrix = te.fit_transform(basket.tolist())
    te_df = pd.DataFrame(te_matrix, columns=te.columns_)

    # Apriori
    itemsets = apriori(te_df, min_support=min_support, use_colnames=True)
    itemsets.sort_values("support", ascending=False, inplace=True)

    # Map back product ids to names if available
    def ids_to_names(itemset):
        if not products.empty and {"product_id", "product_name"}.issubset(products.columns):
            # our columns are product ids, ensure type alignment
            names = []
            for pid in itemset:
                # columns may be ints or strings; try both in map
                try:
                    pid_int = int(pid)
                except:
                    pid_int = pid
                name = products.set_index("product_id")["product_name"].get(pid_int, str(pid))
                names.append(name)
            return tuple(names)
        return tuple(itemset)

    itemsets["itemset_names"] = itemsets["itemsets"].apply(ids_to_names)

    # Association rules
    rules = association_rules(itemsets, metric="confidence", min_threshold=min_conf)
    rules.sort_values(["lift", "confidence", "support"], ascending=False, inplace=True)

    # Pretty names
    def frozenset_to_names(fs):
        if not products.empty and {"product_id", "product_name"}.issubset(products.columns):
            out = []
            for pid in fs:
                try:
                    pid_int = int(pid)
                except:
                    pid_int = pid
                name = products.set_index("product_id")["product_name"].get(pid_int, str(pid))
                out.append(name)
            return tuple(out)
        return tuple(fs)

    rules["antecedents_names"] = rules["antecedents"].apply(frozenset_to_names)
    rules["consequents_names"] = rules["consequents"].apply(frozenset_to_names)

    # Save
    itemsets_fp = Path(OUTPUT_DIR) / "frequent_itemsets.csv"
    rules_fp = Path(OUTPUT_DIR) / "association_rules.csv"
    itemsets.to_csv(itemsets_fp, index=False)
    rules.to_csv(rules_fp, index=False)
    print(f"[OK] Saved itemsets -> {itemsets_fp}\n[OK] Saved rules -> {rules_fp}")

    return itemsets, rules


# ------------------------------
# 3) Network Graph of Association Rules
# ------------------------------

def plot_rules_network(rules: pd.DataFrame, out_png: str = None, max_rules=MAX_RULES_FOR_GRAPH):
    if rules.empty:
        print("[WARN] No rules to plot.")
        return None

    print("[INFO] Building rule network graph…")
    # Choose top rules by lift
    rr = rules.sort_values("lift", ascending=False).head(max_rules).copy()

    G = nx.DiGraph()
    for _, row in rr.iterrows():
        ant = ", ".join(map(str, row["antecedents_names"])) if "antecedents_names" in rr.columns else str(row["antecedents"])
        con = ", ".join(map(str, row["consequents_names"])) if "consequents_names" in rr.columns else str(row["consequents"])
        conf = row.get("confidence", np.nan)
        lift = row.get("lift", np.nan)
        sup = row.get("support", np.nan)

        G.add_node(ant)
        G.add_node(con)
        G.add_edge(ant, con, weight=lift, confidence=conf, support=sup)

    pos = nx.spring_layout(G, seed=RANDOM_STATE, k=0.8)

    plt.figure(figsize=(12, 9))
    nx.draw_networkx_nodes(G, pos, node_size=800)
    nx.draw_networkx_labels(G, pos, font_size=8)

    # Edge widths by lift
    edges = G.edges(data=True)
    widths = [1 + 3 * (d.get('weight', 1) - 1) for (_, _, d) in edges]
    nx.draw_networkx_edges(G, pos, width=widths, arrows=True, arrowstyle='-|>', arrowsize=12)

    # Subtitle
    plt.title("Association Rule Network (edge width ∝ lift)")
    plt.axis('off')

    out_png = out_png or (Path(OUTPUT_DIR) / "association_rules_network.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"[OK] Saved rules network -> {out_png}")
    return out_png


# ------------------------------
# 4) Predict Next Basket Size
# ------------------------------

def engineer_basket_features(orders: pd.DataFrame, items: pd.DataFrame):
    assert {"order_id", "user_id"}.issubset(orders.columns)
    assert {"order_id", "product_id"}.issubset(items.columns)

    basket_sizes = items.groupby("order_id").size().rename("basket_size").reset_index()
    orders2 = orders.merge(basket_sizes, on="order_id", how="left").fillna({"basket_size": 0})

    # Basic chronological features
    if "order_number" not in orders2.columns:
        # create per-user order_number by sorting by order_id as proxy
        orders2 = orders2.sort_values(["user_id", "order_id"]).copy()
        orders2["order_number"] = orders2.groupby("user_id").cumcount() + 1
    else:
        orders2 = orders2.sort_values(["user_id", "order_number"]).copy()

    # Lagged features per user
    orders2["prev_basket_size"] = orders2.groupby("user_id")["basket_size"].shift(1)
    orders2["mean_last3"] = orders2.groupby("user_id")["basket_size"].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).shift(1)

    # Time features if present
    for col in ["order_dow", "order_hour_of_day", "days_since_prior_order"]:
        if col not in orders2.columns:
            orders2[col] = np.nan

    # Target: next order basket size
    orders2["next_basket_size"] = orders2.groupby("user_id")["basket_size"].shift(-1)

    # Drop last order per user (no target)
    feat_cols = ["basket_size", "prev_basket_size", "mean_last3", "order_dow", "order_hour_of_day", "days_since_prior_order"]
    df = orders2.dropna(subset=["next_basket_size"]).copy()
    X = df[feat_cols].fillna(0)
    y = df["next_basket_size"].astype(float)
    return X, y, feat_cols


def train_basket_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"[OK] Basket size prediction – MAE: {mae:.3f}, R^2: {r2:.3f}")

    # Save feature importances
    fi = pd.DataFrame({"feature": X.columns, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
    fi_fp = Path(OUTPUT_DIR) / "basket_feature_importances.csv"
    fi.to_csv(fi_fp, index=False)
    print(f"[OK] Saved feature importances -> {fi_fp}")
    return model, (mae, r2), fi


# ------------------------------
# 5) Customer Segmentation
# ------------------------------

def compute_customer_features(orders: pd.DataFrame, items: pd.DataFrame, products: pd.DataFrame, depts: pd.DataFrame):
    assert {"order_id", "user_id"}.issubset(orders.columns)
    assert {"order_id", "product_id"}.issubset(items.columns)

    # Basket sizes
    basket_sizes = items.groupby("order_id").size().rename("basket_size")
    user_avg_bs = orders.set_index("order_id").join(basket_sizes, how="left")["basket_size"].groupby(orders["user_id"]).mean().fillna(0)

    # Unique products per user & total orders
    user_orders = orders.groupby("user_id").size().rename("num_orders")
    user_unique_prods = items.groupby("user_id").apply(lambda df: df["product_id"].nunique()) if "user_id" in items.columns else \
        items.merge(orders[["order_id", "user_id"]], on="order_id", how="left").groupby("user_id")["product_id"].nunique()

    # Repeat-buy ratio: (# product occurrences that user bought more than once) / total occurrences
    items_u = items.merge(orders[["order_id", "user_id"]], on="order_id", how="left")
    repeats = items_u.groupby(["user_id", "product_id"]).size().groupby("user_id").apply(lambda s: (s[s>1].sum())/s.sum())
    repeats = repeats.rename("repeat_ratio").fillna(0)

    # Department preferences (top 10 depts)
    dept_pref = pd.DataFrame(index=user_orders.index)
    if not products.empty and not depts.empty and {"product_id", "department_id"}.issubset(products.columns) and {"department_id"}.issubset(depts.columns):
        items_up = items_u.merge(products[["product_id", "department_id"]], on="product_id", how="left")
        dept_counts = items_up.groupby(["user_id", "department_id"]).size().rename("cnt").reset_index()
        # Normalize per user
        dept_counts["prop"] = dept_counts.groupby("user_id")["cnt"].transform(lambda s: s / s.sum())
        # Keep top 10 departments overall
        top_depts = dept_counts.groupby("department_id")["cnt"].sum().sort_values(ascending=False).head(10).index
        pivot = dept_counts[dept_counts["department_id"].isin(top_depts)].pivot(index="user_id", columns="department_id", values="prop").fillna(0)
        pivot.columns = [f"dept_{int(c)}_prop" for c in pivot.columns]
        dept_pref = pivot

    feats = pd.concat([
        user_avg_bs.rename("avg_basket_size"),
        user_orders,
        user_unique_prods.rename("unique_products"),
        repeats,
        dept_pref
    ], axis=1).fillna(0)

    return feats


def segment_customers(feats: pd.DataFrame, n_clusters=N_CLUSTERS):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(feats.values)
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(Xs)

    # 2D PCA for plotting
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X2 = pca.fit_transform(Xs)

    seg = feats.copy()
    seg["cluster"] = labels

    seg_fp = Path(OUTPUT_DIR) / "customer_segments.csv"
    seg.to_csv(seg_fp, index=True)
    print(f"[OK] Saved customer segments -> {seg_fp}")

    # Plot
    plt.figure(figsize=(10, 7))
    for c in range(n_clusters):
        mask = labels == c
        plt.scatter(X2[mask, 0], X2[mask, 1], s=25, label=f"Cluster {c}")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("Customer Segments (PCA)")
    plt.legend()
    out_png = Path(OUTPUT_DIR) / "customer_segments_pca.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"[OK] Saved segmentation plot -> {out_png}")

    return seg, (pca, scaler, kmeans)


# ------------------------------
# MAIN
# ------------------------------
if __name__ == "__main__":
    print("========== Customer Buying Patterns Pipeline ==========")
    print(f"DATA_DIR = {DATA_DIR}")
    print(f"OUTPUT_DIR = {OUTPUT_DIR}")

    # Load
    try:
        orders, items = load_orders_and_items(DATA_DIR)
    except Exception as e:
        print("\n[ERROR] Couldn't load required order files.\n" \
              "Please place your CSVs under DATA_DIR with names: order_metadata.csv, order_items_prior.csv (and optionally order_items_train.csv).\n"
              f"Details: {e}\n")
        sys.exit(1)

    products, aisles, depts = load_product_meta()

    # Co-occurrence
    cooc = compute_cooccurrence(items, products, top_k=None)

    # Frequent itemsets & rules
    itemsets, rules = mine_association_rules(items, products,
                                             top_n_for_matrix=TOP_N_FOR_MATRIX,
                                             min_support=MIN_SUPPORT,
                                             min_conf=MIN_CONFIDENCE)

    if not rules.empty:
        plot_rules_network(rules, out_png=Path(OUTPUT_DIR) / "association_rules_network.png", max_rules=MAX_RULES_FOR_GRAPH)

        # Print a few example combinations (like Bread -> Milk)
        preview = rules.head(10)[["antecedents_names", "consequents_names", "support", "confidence", "lift"]]
        preview_fp = Path(OUTPUT_DIR) / "rules_preview_top10.csv"
        preview.to_csv(preview_fp, index=False)
        print(f"[OK] Saved rules preview -> {preview_fp}")

    # Basket size prediction
    try:
        X, y, feat_cols = engineer_basket_features(orders, items)
        if len(X) > 100:  # need some data
            model, (mae, r2), fi = train_basket_model(X, y)
            with open(Path(OUTPUT_DIR) / "basket_model_report.txt", "w") as f:
                f.write(f"MAE: {mae:.4f}\nR2: {r2:.4f}\n")
                f.write("\nFeature Importances:\n")
                for _, row in fi.iterrows():
                    f.write(f"{row['feature']}: {row['importance']:.4f}\n")
            print(f"[OK] Saved basket model report -> {Path(OUTPUT_DIR) / 'basket_model_report.txt'}")
        else:
            print("[WARN] Not enough data points for basket prediction model. Skipping.")
    except Exception as e:
        print(f"[WARN] Basket size prediction step failed: {e}")

    # Customer segmentation
    try:
        feats = compute_customer_features(orders, items, products, depts)
        if feats.shape[0] >= N_CLUSTERS:
            seg, models = segment_customers(feats, n_clusters=N_CLUSTERS)
        else:
            print("[WARN] Not enough customers for segmentation. Skipping.")
    except Exception as e:
        print(f"[WARN] Segmentation step failed: {e}")

    print("\n[DONE] All outputs saved in:", Path(OUTPUT_DIR).resolve())
