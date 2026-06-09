import pandas as pd
import numpy as np
import ast
import os
import time
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

# Helper script for mining association rules globally and per customer segment.

def load_transaction_data(basket_path, clustered_path):
    """Loads and merges transaction baskets with customer segment clusters."""
    print("Loading preprocessed datasets...")
    df_basket = pd.read_csv(basket_path)
    df_clustered = pd.read_csv(clustered_path)
    
    # Parse list of goods from string representations to python lists
    print("Parsing goods list items...")
    df_basket['goods_list'] = df_basket['list_of_goods'].apply(ast.literal_eval)
    
    # Merge datasets to link each transaction to its customer's cluster label
    print("Linking transactions to customer clusters...")
    df_merged = pd.merge(df_basket, df_clustered[['customer_id', 'cluster', 'is_outlier']], on='customer_id', how='inner')
    
    return df_merged

def mine_rules_for_segment(transactions, segment_name, min_support=0.01, min_confidence=0.1, min_lift=1.0):
    """
    Applies FP-Growth and mines association rules for a list of transactions.
    Converts frozensets to strings and adds segment metadata.
    """
    print(f"\n--- Mining Association Rules for: {segment_name} (n={len(transactions)} transactions) ---")
    start_time = time.time()
    
    if len(transactions) == 0:
        print("No transactions found for this segment.")
        return pd.DataFrame()
        
    # One-hot encode transactions
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_onehot = pd.DataFrame(te_ary, columns=te.columns_)
    
    # Find frequent itemsets using FP-growth (much faster than Apriori)
    print(f"Running FP-Growth (min_support={min_support})...")
    frequent_itemsets = fpgrowth(df_onehot, min_support=min_support, use_colnames=True)
    print(f"Found {len(frequent_itemsets)} frequent itemsets.")
    
    if len(frequent_itemsets) == 0:
        return pd.DataFrame()
        
    # Mine association rules
    print(f"Generating association rules (min_lift_threshold={min_lift})...")
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
    
    if len(rules) == 0:
        print("No association rules found.")
        return pd.DataFrame()
        
    # Filter rules by confidence threshold
    rules = rules[rules['confidence'] >= min_confidence].copy()
    print(f"Found {len(rules)} rules satisfying confidence >= {min_confidence}.")
    
    # Clean output: Convert frozenset objects to comma-separated strings
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
    
    # Add segment identifier
    rules['segment'] = segment_name
    
    # Reorder columns for clarity
    cols = ['segment', 'antecedents', 'consequents', 'antecedent support', 
            'consequent support', 'support', 'confidence', 'lift', 'leverage', 'conviction']
    rules = rules[cols]
    
    # Sort by lift descending
    rules = rules.sort_values(by='lift', ascending=False)
    
    end_time = time.time()
    print(f"Mining completed in {end_time - start_time:.2f} seconds.")
    
    return rules

def main():
    # Define file paths relative to script directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    basket_path = os.path.join(base_dir, "Data", "preprocessed_basket.csv")
    clustered_path = os.path.join(base_dir, "Data", "preprocessed_info_clustered.csv")
    output_path = os.path.join(base_dir, "Data", "association_rules_by_cluster.csv")
    
    # Load data
    df_merged = load_transaction_data(basket_path, clustered_path)
    
    all_rules = []
    
    # 1. Mine rules globally (all customers)
    global_transactions = df_merged['goods_list'].tolist()
    global_rules = mine_rules_for_segment(
        global_transactions, 
        "Global", 
        min_support=0.01, 
        min_confidence=0.15, 
        min_lift=1.2
    )
    if not global_rules.empty:
        all_rules.append(global_rules)
        print("\nTop 5 Global Rules:")
        print(global_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(5))
        
    # 2. Mine rules specifically for each cluster with tailored parameters
    cluster_params = {
        0: {"min_support": 0.02, "min_confidence": 0.25, "min_lift": 1.5},
        1: {"min_support": 0.015, "min_confidence": 0.20, "min_lift": 1.3},
        2: {"min_support": 0.015, "min_confidence": 0.20, "min_lift": 1.3},
        3: {"min_support": 0.02, "min_confidence": 0.25, "min_lift": 1.5}  
    }
    
    clusters = sorted(df_merged['cluster'].unique())
    for cluster_id in clusters:
        cluster_txs = df_merged[df_merged['cluster'] == cluster_id]['goods_list'].tolist()
        segment_name = f"Cluster {cluster_id}"
        
        # Retrieve tailored parameters for this cluster
        params = cluster_params.get(cluster_id, {"min_support": 0.01, "min_confidence": 0.1, "min_lift": 1.0})
        cluster_rules = mine_rules_for_segment(
            cluster_txs, 
            segment_name, 
            min_support=params["min_support"], 
            min_confidence=params["min_confidence"], 
            min_lift=params["min_lift"]
        )
        
        if not cluster_rules.empty:
            all_rules.append(cluster_rules)
            print(f"\nTop 5 Rules for {segment_name}:")
            print(cluster_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(5))
            
    # Combine and save all rules to CSV
    if all_rules:
        combined_rules_df = pd.concat(all_rules, ignore_index=True)
        combined_rules_df.to_csv(output_path, index=False)
        print(f"\nSaved all association rules to: {output_path}")
        print(f"Total rules generated across all segments: {len(combined_rules_df)}")
    else:
        print("No rules were generated across any segments.")

if __name__ == "__main__":
    main()
