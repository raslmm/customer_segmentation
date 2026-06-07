import pandas as pd
import numpy as np
import ast
import os

# Based on the ensights from EDA, I did a preprocessing of customer and basket data.

def clean_and_parse_basket(goods_str):
    """
    Parses a string representing a list of items, normalizes each item
    by converting it to lowercase, stripping whitespace, and returns it as a string list representation.
    """
    try:
        # Safely evaluate string list to actual Python list
        lst = ast.literal_eval(goods_str)
        # Lowercase and strip whitespace from each product
        cleaned_list = [item.strip().lower() for item in lst]
        return str(cleaned_list)
    except Exception:
        return "[]"

def preprocess_basket(input_path, output_path):
    print(f"Loading raw basket data from: {input_path}")
    df_basket = pd.read_csv(input_path)
    
    print("Preprocessing basket data (parsing list_of_goods and cleaning products)...")
    # Clean and parse the list of goods
    df_basket['list_of_goods'] = df_basket['list_of_goods'].apply(clean_and_parse_basket)
    
    print(f"Saving preprocessed basket data to: {output_path}")
    df_basket.to_csv(output_path, index=False)
    print("Preprocessing of customer_basket completed successfully!")
    return df_basket

def preprocess_info(input_path, output_path, df_basket):
    print(f"Loading raw customer info data from: {input_path}")
    df_info = pd.read_csv(input_path)
    
    # 1. Feature Engineering: Education Level
    print("Extracting education levels from customer names...")
    # Extract Bsc., Msc., Phd. from customer name
    df_info['education_level'] = df_info['customer_name'].str.extract(r'(Bsc\.|Msc\.|Phd\.)')[0].str.replace('.', '', regex=False)
    # Fill remaining names with 'Other' (assuming they represent customers without these specific degrees mentioned)
    df_info['education_level'] = df_info['education_level'].fillna('Other')
    
    # 2. Feature Engineering: Age
    print("Computing customer age from birthdate...")
    # Convert customer_birthdate to datetime (coerce invalid formats to NaT)
    birthdates = pd.to_datetime(df_info['customer_birthdate'], format="%m/%d/%Y %I:%M %p", errors='coerce')
    # Calculate age using 2026 as the reference year
    df_info['age'] = 2026 - birthdates.dt.year
    
    # 3. Feature Engineering: Loyalty Card Indicator
    print("Creating binary loyalty card indicator...")
    # 1 if loyalty_card_number is not null, 0 otherwise
    df_info['has_loyalty_card'] = df_info['loyalty_card_number'].notnull().astype(int)
    
    # 4. Impute Missing Values
    print("Imputing missing values...")
    
    # 4.1 Impute complaints with 0.0 (assuming no complaints if missing)
    if 'number_complaints' in df_info.columns:
        df_info['number_complaints'] = df_info['number_complaints'].fillna(0.0)
        
    # 4.2 Impute demographic and store visit variables with medians
    impute_median_cols = [
        'kids_home', 'teens_home', 'distinct_stores_visited', 'typical_hour',
        'percentage_of_products_bought_promotion', 'age', 'year_first_transaction'
    ]
    for col in impute_median_cols:
        if col in df_info.columns:
            median_val = df_info[col].median()
            df_info[col] = df_info[col].fillna(median_val)
            
    # 4.3 Impute category spend columns using KNNImputer
    print("Imputing category spend columns using KNN Imputer...")
    spend_cols = [
        'lifetime_spend_groceries', 'lifetime_spend_electronics', 'lifetime_spend_vegetables',
        'lifetime_spend_nonalcohol_drinks', 'lifetime_spend_alcohol_drinks',
        'lifetime_spend_meat', 'lifetime_spend_fish', 'lifetime_spend_hygiene',
        'lifetime_spend_petfood', 'lifetime_spend_videogames'
    ]
    
    # Extract temporary demographic features (with no missing values now) to guide KNN matching
    df_info['customer_gender'] = df_info['customer_gender'].fillna(df_info['customer_gender'].mode()[0])
    encoded_demographics = pd.get_dummies(df_info[['customer_gender', 'education_level']], dtype=int)
    
    demographic_cols = [
        'kids_home', 'teens_home', 'number_complaints', 'distinct_stores_visited', 
        'typical_hour', 'percentage_of_products_bought_promotion', 'age', 
        'year_first_transaction', 'has_loyalty_card'
    ]
    
    # Build combined DataFrame for matching
    matching_cols = demographic_cols + list(encoded_demographics.columns) + spend_cols
    matching_df = pd.concat([df_info[demographic_cols], encoded_demographics, df_info[spend_cols]], axis=1)
    
    # Scale combined features to ensure distance calculation is unit-independent
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import KNNImputer
    
    scaler = StandardScaler()
    scaled_matching = scaler.fit_transform(matching_df)
    
    # Fit and transform KNNImputer (n_neighbors=5)
    imputer = KNNImputer(n_neighbors=5)
    imputed_scaled = imputer.fit_transform(scaled_matching)
    
    # Inverse transform to retrieve raw currencies/scales
    imputed_raw = scaler.inverse_transform(imputed_scaled)
    imputed_df = pd.DataFrame(imputed_raw, columns=matching_cols)
    
    # Assign imputed spends back to original DataFrame
    df_info[spend_cols] = imputed_df[spend_cols]
            
    # 5. Feature Engineering: Total Spend (Done after imputation to avoid missing sums)
    print("Computing total spending feature...")
    df_info['total_spend'] = df_info[spend_cols].sum(axis=1)
    
    # 6. Categorical Encoding (One-Hot Encoding)
    print("Performing one-hot encoding for categorical features...")
    # Ensure gender is filled or handled (no missing values, but just in case, fillna with mode)
    df_info['customer_gender'] = df_info['customer_gender'].fillna(df_info['customer_gender'].mode()[0])
    
    # Perform one-hot encoding for customer_gender and education_level
    # I set dtype=int to get 0 and 1 columns
    encoded_df = pd.get_dummies(df_info[['customer_gender', 'education_level']], dtype=int)
    
    # Combine back with the main dataframe
    df_preprocessed = pd.concat([df_info, encoded_df], axis=1)
    
    # 7. Drop Redundant Columns
    # Drop original raw text/date/id columns that aren't useful for numerical models directly
    cols_to_drop = [
        'customer_name', 'customer_birthdate', 'customer_gender', 
        'loyalty_card_number', 'education_level'
    ]
    print(f"Dropping raw/redundant columns: {cols_to_drop}")
    df_preprocessed = df_preprocessed.drop(columns=cols_to_drop, errors='ignore')
    
    # 8. Integrate Transactional Metrics from Baskets
    print("Integrating transactional metrics from baskets...")
    # Parse list_of_goods to get basket sizes
    def get_basket_size(goods_str):
        try:
            return len(ast.literal_eval(goods_str))
        except Exception:
            return 0
        
    df_basket['basket_size'] = df_basket['list_of_goods'].apply(get_basket_size)
    
    # Aggregate per customer
    print("Aggregating transactional metrics per customer...")
    cust_basket_metrics = df_basket.groupby('customer_id').agg(
        total_transactions=('invoice_id', 'count'),
        avg_basket_size=('basket_size', 'mean'),
        total_items_bought=('basket_size', 'sum')
    ).reset_index()
    
    # Merge with preprocessed customer info
    df_preprocessed = pd.merge(df_preprocessed, cust_basket_metrics, on='customer_id', how='left')
    
    # Fill missing values with 0 for customers without transactions in the basket log
    fill_cols = ['total_transactions', 'avg_basket_size', 'total_items_bought']
    df_preprocessed[fill_cols] = df_preprocessed[fill_cols].fillna(0.0)

    # Reorder columns to have customer_id first
    cols = ['customer_id'] + [c for c in df_preprocessed.columns if c != 'customer_id']
    df_preprocessed = df_preprocessed[cols]
    
    print(f"Saving preprocessed customer info to: {output_path}")
    df_preprocessed.to_csv(output_path, index=False)
    print("Preprocessing of customer_info completed successfully!")

def main():
    # Define file paths relative to this script
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_basket_path = os.path.join(base_dir, "Data", "customer_basket.csv")
    raw_info_path = os.path.join(base_dir, "Data", "customer_info.csv")
    
    prep_basket_path = os.path.join(base_dir, "Data", "preprocessed_basket.csv")
    prep_info_path = os.path.join(base_dir, "Data", "preprocessed_info.csv")
    
    # Preprocess basket data first
    df_basket_prep = preprocess_basket(raw_basket_path, prep_basket_path)
    
    # Preprocess customer info data using the basket results
    preprocess_info(raw_info_path, prep_info_path, df_basket_prep)
    
    print("Centralized preprocessing pipeline run completed successfully!")

if __name__ == "__main__":
    main()
