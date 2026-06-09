import pandas as pd

df = pd.read_csv('Data/association_rules_by_cluster.csv')

for cluster in df['segment'].unique():
    cdf = df[df['segment'] == cluster].sort_values('lift', ascending=False)
    print(f'\nCluster {cluster}:')
    seen_items = set()
    count = 0
    for _, row in cdf.iterrows():
        ant_str = row['antecedents'].replace("frozenset({", "").replace("})", "").replace("'", "")
        con_str = row['consequents'].replace("frozenset({", "").replace("})", "").replace("'", "")
        
        ant = frozenset([x.strip() for x in ant_str.split(',')])
        con = frozenset([x.strip() for x in con_str.split(',')])
        
        combo = ant.union(con)
        if len(combo.intersection(seen_items)) == 0:
            seen_items.update(combo)
            ant_list = ", ".join(list(ant))
            con_list = ", ".join(list(con))
            print(f"[{ant_list}] -> [{con_list}] (Conf: {row['confidence']:.1%}, Supp: {row['support']:.1%}, Lift: {row['lift']:.2f})")
            count += 1
            if count == 3:
                break
