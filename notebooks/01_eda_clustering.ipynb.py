import pandas as pd

df = pd.read_csv("../data/games.csv")

df = df.drop_duplicates(subset=["id"])

numeric_columns = [
    "turns",
    "white_rating",
    "black_rating",
    "opening_ply"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=["turns"])
df = df[df["turns"] >= 4]

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

for column in numeric_columns:
    df[column] = df[column].astype("Int64")

categorical_columns = [
    "victory_status",
    "winner",
    "increment_code",
    "opening_eco",
    "opening_name"
]

for column in categorical_columns:
    df[column] = df[column].fillna("Unknown")

df["rated"] = df["rated"].fillna(False).astype(bool)
df["moves"] = df["moves"].fillna("").astype(str)

df = df.dropna(subset=["id", "white_id", "black_id"])

df.to_csv("../data/games_clean.csv", index=False)
