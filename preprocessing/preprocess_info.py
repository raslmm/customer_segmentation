import pandas as pd
import numpy as np
import os

# Based on the ensights from EDA, I did a preprocessing of the customer data.

def main():
    # Define file paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, "Data", "customer_info.csv")
    output_path = os.path.join(base_dir, "Data", "preprocessed_info.csv")
    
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
    print("Imputing missing values with medians...")
    
    # Identifying numerical columns that need imputation
    # I will list specific numeric columns to be safe and precise
    impute_cols = [
        'kids_home', 'teens_home', 'number_complaints', 'distinct_stores_visited',
        'typical_hour', 'percentage_of_products_bought_promotion', 'age',
        'lifetime_spend_groceries', 'lifetime_spend_electronics', 'lifetime_spend_vegetables',
        'lifetime_spend_nonalcohol_drinks', 'lifetime_spend_alcohol_drinks',
        'lifetime_spend_meat', 'lifetime_spend_fish', 'lifetime_spend_hygiene',
        'lifetime_spend_petfood', 'lifetime_spend_videogames', 'lifetime_total_distinct_products',
        'year_first_transaction'
    ]
    
    # Impute missing values in these columns with their median values
    for col in impute_cols:
        if col in df_info.columns:
            median_val = df_info[col].median()
            df_info[col] = df_info[col].fillna(median_val)
            
    # 5. Feature Engineering: Total Spend (Done after imputation to avoid missing sums)
    print("Computing total spending feature...")
    spend_cols = [col for col in df_info.columns if 'spend_' in col]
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
    # Drop original raw text/date/id columns that aren't useful for numercal models directly
    cols_to_drop = [
        'customer_name', 'customer_birthdate', 'customer_gender', 
        'loyalty_card_number', 'education_level'
    ]
    print(f"Dropping raw/redundant columns: {cols_to_drop}")
    df_preprocessed = df_preprocessed.drop(columns=cols_to_drop, errors='ignore')
    
    # Reorder columns to have customer_id first
    cols = ['customer_id'] + [c for c in df_preprocessed.columns if c != 'customer_id']
    df_preprocessed = df_preprocessed[cols]
    
    print(f"Saving preprocessed customer info to: {output_path}")
    df_preprocessed.to_csv(output_path, index=False)
    print("Preprocessing of customer_info completed successfully!")

if __name__ == "__main__":
    main()
