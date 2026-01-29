import pandas as pd
import numpy as np

pd.set_option('future.no_silent_downcasting', True)

# Question 1
df = pd.DataFrame({
    "age": [25, "unknown", 30, "NA", 40],
    "salary": ["5000", "N/A", "?", "7000", "not reported"],
    "city": ["Riyadh", "Jeddah", "unknown", "Dammam", "Riyadh"]
})

missing_tokens = ["N/A", "NA", "not reported", "unknown", "?"]
df = df.replace(missing_tokens, np.nan)
print(df)

# Question 2
missing_percentage = (df.isna().mean() * 100).round(2)
print(missing_percentage)

# Question 3
print("The salary column is most harmful because Linear and Neural models depend on numeric features and missing values in salary directly affect model training and predictions.")
