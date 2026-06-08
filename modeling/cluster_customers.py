import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Helper script for clustering the customer info data with DBSCAN and UMAP.

def load_data(file_path):
    """Loads the preprocessed customer info dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Preprocessed file not found at: {file_path}")
    print(f"Loading data from: {file_path}")
    return pd.read_csv(file_path)

def scale_features(df):
    """
    Prepares and scales the features for clustering.
    Excludes identifiers, geospatial coordinates, redundant metrics (total_spend),
    outlier indicators, and scaled categorical dummy variables to ensure high-quality clustering.
    """
    cols_to_exclude = [
        'customer_id', 'cluster', 'is_outlier', 'latitude', 'longitude', 'total_spend',
        'total_items_bought',
        'customer_gender_female', 'customer_gender_male',
        'education_level_Bsc', 'education_level_Msc', 'education_level_Other', 'education_level_Phd'
    ]
    features_df = df.drop(columns=cols_to_exclude, errors='ignore')
    
    # Scale all features to ensure equal distance weighting in K-Means/DBSCAN
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(features_df)
    
    return scaled_array, scaler, features_df.columns

def evaluate_and_plot_kmeans(scaled_data, max_k=8, sample_size=5000, random_state=42):
    """
    Evaluates K-Means clustering for K from 2 to max_k.
    Saves the Inertia and Silhouette plot to disk.
    """
    k_values = range(2, max_k + 1)
    inertias = []
    silhouette_scores = []
    
    # Sample data for silhouette score calculation to avoid memory/speed issues
    np.random.seed(random_state)
    if len(scaled_data) > sample_size:
        indices = np.random.choice(len(scaled_data), sample_size, replace=False)
        sampled_data = scaled_data[indices]
    else:
        sampled_data = scaled_data
        
    print("Evaluating K-Means performance across different cluster sizes...")
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        kmeans.fit(scaled_data)
        
        # Calculate WCSS (Within-Cluster Sum of Squares) / Inertia
        inertias.append(kmeans.inertia_)
        
        # Calculate Silhouette Score on the sampled data
        labels_sample = kmeans.predict(sampled_data)
        score = silhouette_score(sampled_data, labels_sample)
        silhouette_scores.append(score)
        print(f"K = {k}: Inertia = {kmeans.inertia_:.2f}, Silhouette Score = {score:.4f}")
        
    # Plotting WCSS and Silhouette Scores
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Number of Clusters (K)')
    ax1.set_ylabel('Inertia (WCSS)', color=color)
    ax1.plot(k_values, inertias, 'o-', color=color, linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)

    # Instantiate a second axes that shares the same x-axis
    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel('Silhouette Score', color=color)
    ax2.plot(k_values, silhouette_scores, 's-', color=color, linewidth=2)
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('K-Means Evaluation: Elbow Curve & Silhouette Scores')
    fig.tight_layout()
    
    # Save the plot
    base_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(base_dir, "kmeans_evaluation.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved evaluation plot to: {plot_path}")

def run_final_clustering(df, scaled_data, n_clusters, random_state=42):
    """
    Runs DBSCAN to isolate multidimensional outliers (using ball_tree to avoid MemoryError).
    Runs K-Means with the chosen cluster count on the clean data.
    Assigns outliers to their nearest K-Means cluster using Euclidean distance.
    Saves the assignments and returns the dataframe.
    """
    from sklearn.cluster import DBSCAN
    from sklearn.metrics.pairwise import euclidean_distances

    # 1. Run DBSCAN for Outlier Detection (using ball_tree to protect memory)
    print("Running DBSCAN for outlier detection (eps=5.0, min_samples=44, algorithm='ball_tree')...")
    dbscan = DBSCAN(eps=5.0, min_samples=44, algorithm='ball_tree')
    db_labels = dbscan.fit_predict(scaled_data)
    
    is_outlier = (db_labels == -1)
    n_outliers = np.sum(is_outlier)
    print(f"DBSCAN detected {n_outliers} outliers ({n_outliers / len(df) * 100:.2f}%)")
    
    df['is_outlier'] = is_outlier.astype(int)
    
    # Separate data into clean and outlier sets
    scaled_clean = scaled_data[~is_outlier]
    scaled_outliers = scaled_data[is_outlier]
    
    # 2. Train K-Means on Clean Data
    print(f"Running K-Means model with {n_clusters} clusters on clean data (n={len(scaled_clean)})...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    clean_labels = kmeans.fit_predict(scaled_clean)
    
    # Initialize array for final labels
    final_clusters = np.zeros(len(df), dtype=int)
    final_clusters[~is_outlier] = clean_labels
    
    # 3. Assign Outliers to Nearest Cluster Centroid
    if n_outliers > 0:
        print("Mapping DBSCAN outliers to their closest K-Means centroids...")
        centroids = kmeans.cluster_centers_
        dist_matrix = euclidean_distances(scaled_outliers, centroids)
        outlier_labels = np.argmin(dist_matrix, axis=1)
        final_clusters[is_outlier] = outlier_labels
        
    df['cluster'] = final_clusters
    
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clustered_path = os.path.join(base_dir, "Data", "preprocessed_info_clustered.csv")
    mapping_path = os.path.join(base_dir, "Data", "customer_clusters.csv")
    
    # Save complete dataset with cluster assignments
    df.to_csv(clustered_path, index=False)
    print(f"Saved complete clustered dataset to: {clustered_path}")
    
    # Save the required mapping file (customer_id -> cluster)
    mapping_df = df[['customer_id', 'cluster']]
    mapping_df.to_csv(mapping_path, index=False)
    print(f"Saved customer mapping file to: {mapping_path}")
    
    return df

def plot_umap_clusters(scaled_data, labels, is_outlier, random_state=42):
    """
    Projects the full scaled dataset to 2D using UMAP and generates a scatter plot.
    Points are colored by their cluster label, and outliers are plotted with a distinct shape.
    """
    import umap
    print("Generating 2D UMAP embedding of the full dataset (n=33038)...")
    
    # Fit UMAP
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=random_state)
    embedding = reducer.fit_transform(scaled_data)
    
    # Convert to DataFrame
    umap_df = pd.DataFrame(embedding, columns=['UMAP 1', 'UMAP 2'])
    umap_df['cluster'] = labels.values if isinstance(labels, pd.Series) else labels
    umap_df['is_outlier'] = is_outlier.values if isinstance(is_outlier, pd.Series) else is_outlier
    
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    # Plot non-outliers
    sns.scatterplot(
        data=umap_df[umap_df['is_outlier'] == 0],
        x='UMAP 1', y='UMAP 2',
        hue='cluster',
        palette='Set1',
        alpha=0.6,
        s=15,
        edgecolor=None
    )
    
    # Highlight outliers
    if umap_df['is_outlier'].sum() > 0:
        sns.scatterplot(
            data=umap_df[umap_df['is_outlier'] == 1],
            x='UMAP 1', y='UMAP 2',
            hue='cluster',
            palette='Set1',
            marker='X',
            s=40,
            edgecolor='black',
            linewidth=0.5,
            legend=False
        )
        
    plt.title('UMAP 2D Projection: Customer Segments & DBSCAN Outliers', fontsize=14, fontweight='bold')
    plt.xlabel('UMAP Dimension 1', fontsize=11)
    plt.ylabel('UMAP Dimension 2', fontsize=11)
    plt.tight_layout()
    
    # Save the plot
    base_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(base_dir, "umap_clusters.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved UMAP cluster plot to: {plot_path}")

def plot_cluster_profiles(df_clustered):
    """
    Computes cluster profile characteristics and saves a multi-panel dashboard plot.
    """
    print("Generating cluster profiling plot...")
    
    # We want to plot several key features across clusters
    features_to_plot = [
        ('total_spend', 'Total Spend ($)', 'crest'),
        ('total_transactions', 'Total Transactions', 'magma'),
        ('avg_basket_size', 'Avg Basket Size', 'viridis'),
        ('total_items_bought', 'Total Items Bought', 'flare'),
        ('age', 'Age (Years)', 'coolwarm'),
        ('kids_home', 'Kids at Home', 'Blues'),
        ('teens_home', 'Teens at Home', 'Oranges'),
        ('has_loyalty_card', 'Loyalty Card Rate', 'autumn'),
        ('number_complaints', 'Complaints (Mean)', 'Reds')
    ]
    
    # Set up matplotlib figure
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    axes = axes.flatten()
    
    for i, (col, title, palette) in enumerate(features_to_plot):
        ax = axes[i]
        # Calculate cluster means
        means = df_clustered.groupby('cluster')[col].mean().reset_index()
        
        # Plot
        sns.barplot(data=means, x='cluster', y=col, ax=ax, palette='Set2', hue='cluster', legend=False)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Cluster', fontsize=10)
        ax.set_ylabel('')
        
        # Add labels on top of the bars
        for p in ax.patches:
            val = p.get_height()
            if col == 'total_spend':
                ax.annotate(f"${val:,.2f}", (p.get_x() + p.get_width() / 2., val),
                            ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
            elif col == 'has_loyalty_card':
                ax.annotate(f"{val*100:.1f}%", (p.get_x() + p.get_width() / 2., val),
                            ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
            else:
                ax.annotate(f"{val:.2f}", (p.get_x() + p.get_width() / 2., val),
                            ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
                            
    plt.suptitle('Customer Segment Profiles (Feature Means by Cluster)', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save the profile plot
    base_dir = os.path.dirname(os.path.abspath(__file__))
    profile_plot_path = os.path.join(base_dir, "cluster_profiles.png")
    plt.savefig(profile_plot_path, dpi=300)
    plt.close()
    print(f"Saved cluster profiling plot to: {profile_plot_path}")

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, "Data", "preprocessed_info.csv")
    
    # Load and scale
    df = load_data(input_path)
    scaled_data, _, _ = scale_features(df)
    
    # Run DBSCAN temporarily using ball_tree to isolate outliers for K-Means evaluation
    from sklearn.cluster import DBSCAN
    dbscan = DBSCAN(eps=5.0, min_samples=44, algorithm='ball_tree')
    db_labels = dbscan.fit_predict(scaled_data)
    is_outlier = (db_labels == -1)
    scaled_clean = scaled_data[~is_outlier]
    
    # Run K-Means evaluation on clean data and save WCSS/Silhouette plot
    evaluate_and_plot_kmeans(scaled_clean, max_k=8)
    
    # Run final K-Means with 3 clusters, separating outliers and mapping them back to centroids
    df_clustered = run_final_clustering(df, scaled_data, n_clusters=3)
    
    # Generate and save UMAP clusters plot on the full dataset
    plot_umap_clusters(scaled_data, df_clustered['cluster'], df_clustered['is_outlier'])
    
    # Generate and save cluster profiles plot
    plot_cluster_profiles(df_clustered)

if __name__ == "__main__":
    main()
