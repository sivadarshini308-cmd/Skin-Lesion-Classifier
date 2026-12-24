import pandas as pd

from src.config import SPLIT_CSV

df = pd.read_csv(SPLIT_CSV)
print("Columns:", list(df.columns))
print("Total images:", len(df))
print("Duplicate images:", df["image_id"].duplicated().sum())

# How many images are in each set
print("\nImages per set:")
print(df["split"].value_counts())

# Class percentage in each set
print("\nClass % per set:")
print((pd.crosstab(df["dx"], df["split"], normalize="columns") * 100).round(1))

# A lesion must appear in only one set
leaks = (df.groupby("lesion_id")["split"].nunique() > 1).sum()
print("\nLesions in more than one set:", leaks)