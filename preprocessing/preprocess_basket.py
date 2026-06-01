import pandas as pd
import ast
import os

# Based on the ensights from EDA, I did a preprocessing of the basket data.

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

def main():
    # Define file paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, "Data", "customer_basket.csv")
    output_path = os.path.join(base_dir, "Data", "preprocessed_basket.csv")
    
    print(f"Loading raw basket data from: {input_path}")
    df_basket = pd.read_csv(input_path)
    
    print("Preprocessing basket data (parsing list_of_goods and cleaning products)...")
    # Clean and parse the list of goods
    df_basket['list_of_goods'] = df_basket['list_of_goods'].apply(clean_and_parse_basket)
    
    print(f"Saving preprocessed basket data to: {output_path}")
    df_basket.to_csv(output_path, index=False)
    print("Preprocessing of customer_basket completed successfully!")

if __name__ == "__main__":
    main()
