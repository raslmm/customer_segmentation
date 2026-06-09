# Customer Segmentation

This project implements a behavioral customer segmentation model to identify distinct purchasing personas and design targeted marketing campaigns. Using K-Means clustering ($K=4$) and Association Rule Mining, the analysis uncovers specific customer habits, such as promotion sensitivity and frequent healthy spending, to drive actionable business strategies.

## Directory Structure

*   **`Data/`** - Contains the raw, cleaned, and engineered datasets used throughout the project.
*   **`EDA/`** - Exploratory Data Analysis scripts and visualizations to understand distributions, outliers, and feature relationships.
*   **`preprocessing/`** - Data cleaning, feature engineering, and scaling scripts to prepare the dataset for modeling.
*   **`modeling/`** - Core machine learning models, including the K-Means clustering implementation and Association Rules mining for each cluster.
*   **`cluster tests/`** - Automated testing suite and validation scripts (e.g., silhouette and elbow methods) to evaluate different values of $K$ and feature sets.
