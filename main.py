import pandas as pd

df = pd.read_csv("data/games.csv")

print("Початкова кількість записів:", len(df))
print("\nПропуски до очищення:")
print(df.isnull().sum())

df = df.drop_duplicates()

print("\nКількість записів після видалення дублікатів:", len(df))


numeric_columns = [
    "turns",
    "white_rating",
    "black_rating",
    "opening_ply"
]

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

categorical_columns = [
    "victory_status",
    "winner",
    "increment_code",
    "opening_eco",
    "opening_name"
]

for column in categorical_columns:
    df[column] = df[column].fillna("Unknown")

df["rated"] = df["rated"].fillna(False)

df["moves"] = df["moves"].fillna("")
df = df.dropna(subset=["id", "white_id", "black_id"])

print("\nПропуски після очищення:")
print(df.isnull().sum())
print("\nКількість записів після очищення:", len(df))

df.to_csv("data/games_cleaned.csv", index=False)

print("\nОчищений файл збережено як games_cleaned.csv")
