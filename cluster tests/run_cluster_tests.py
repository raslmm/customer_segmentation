import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.cluster import DBSCAN

# Define paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_path = os.path.join(base_dir, "Data", "preprocessed_info.csv")
output_dir = os.path.join(base_dir, "cluster tests")
os.makedirs(output_dir, exist_ok=True)

# Load data
print(f"Loading preprocessed customer info from: {input_path}")
df = pd.read_csv(input_path)

# Prepare and scale features (using our clean, behavior-driven feature set)
cols_to_exclude = [
    'customer_id', 'cluster', 'is_outlier', 'latitude', 'longitude', 'total_spend',
    'total_items_bought', 'year_first_transaction',
    'customer_gender_female', 'customer_gender_male',
    'education_level_Bsc', 'education_level_Msc', 'education_level_Other', 'education_level_Phd'
]
features_df = df.drop(columns=cols_to_exclude, errors='ignore')

scaler = StandardScaler()
scaled_data = scaler.fit_transform(features_df)

# Run DBSCAN to isolate outliers
print("Running DBSCAN for outlier detection...")
dbscan = DBSCAN(eps=5.0, min_samples=44, algorithm='ball_tree')
db_labels = dbscan.fit_predict(scaled_data)
is_outlier = (db_labels == -1)
scaled_clean = scaled_data[~is_outlier]
df_clean = df[~is_outlier].copy()

# Add degree_rate for profiling
df_clean['degree_rate'] = 1 - df_clean['education_level_Other']

features_to_plot = [
    ('total_spend', 'Total Spend ($)'),
    ('total_transactions', 'Total Transactions'),
    ('avg_basket_size', 'Avg Basket Size'),
    ('age', 'Age (Years)'),
    ('kids_home', 'Kids at Home'),
    ('teens_home', 'Teens at Home'),
    ('has_loyalty_card', 'Loyalty Card Rate'),
    ('degree_rate', 'Academic Degree Rate'),
    ('percentage_of_products_bought_promotion', 'Promo Rate')
]



for k in range(2, 8):
    print(f"\n--- Running clustering for K = {k} ---")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_clean)
    df_clean['cluster'] = labels
    
    # Calculate stats
    score = silhouette_score(scaled_clean, labels)
    sizes = df_clean['cluster'].value_counts().sort_index()
    
    # Plotting cluster profile dashboard
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    axes = axes.flatten()
    
    for i, (col, title) in enumerate(features_to_plot):
        ax = axes[i]
        means = df_clean.groupby('cluster')[col].mean().reset_index()
        sns.barplot(data=means, x='cluster', y=col, ax=ax, palette='Set2', hue='cluster', legend=False)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Cluster', fontsize=10)
        ax.set_ylabel('')
        
        # Add labels
        for p in ax.patches:
            val = p.get_height()
            if col == 'total_spend':
                ax.annotate(f"${val:,.2f}", (p.get_x() + p.get_width() / 2., val),
                            ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
            elif col in ['has_loyalty_card', 'degree_rate', 'percentage_of_products_bought_promotion']:
                ax.annotate(f"{val*100:.1f}%", (p.get_x() + p.get_width() / 2., val),
                            ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
            else:
                ax.annotate(f"{val:.2f}", (p.get_x() + p.get_width() / 2., val),
                            ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
                            
    plt.suptitle(f'Customer Profiles for K={k} Clusters (Silhouette Score: {score:.4f})', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f"cluster_profile_k{k}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved profile dashboard to: {plot_path}")
    print(f"Silhouette Score: {score:.4f}")
    print("Cluster Sizes:")
    for cid, size in sizes.items():
        pct = size / len(df_clean) * 100
        print(f"  Cluster {cid}: {size} customers ({pct:.1f}%)")

print("\nClustering and profile dashboard creation completed successfully!")
