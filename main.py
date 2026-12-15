import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

df = pd.read_csv("data/games_cleaned.csv")

df["white_rating"] = pd.to_numeric(
    df["white_rating"], errors="coerce"
)
df["black_rating"] = pd.to_numeric(
    df["black_rating"], errors="coerce"
)

for col in ["winner", "victory_status", "opening_name"]:
    df[col] = df[col].astype("string").str.strip().str.lower()

df = df.drop_duplicates()

print("Кількість партій:", len(df))
print("\nПропущені значення:")
print(df.isnull().sum())

winner_counts = df["winner"].value_counts()

print("\nРезультати партій:")
print(winner_counts)

winner_percent = (
    winner_counts / len(df) * 100
).round(2)

print("\nВідсоток результатів:")
print(winner_percent)

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="winner",
    order=["white", "black", "draw"]
)

plt.title("Розподіл результатів шахових партій")
plt.xlabel("Переможець")
plt.ylabel("Кількість партій")
plt.show()
plt.figure(figsize=(8, 5))

winner_percent.plot(
    kind="bar",
    color=["skyblue", "salmon", "gray"]
)

plt.title("Відсоток перемог білих, чорних та нічиїх")
plt.xlabel("Результат")
plt.ylabel("Відсоток (%)")
plt.xticks(rotation=0)
plt.show()

decisive = df[df["winner"].isin(["white", "black"])]

if len(decisive) > 0:
    decisive_percent = (
        decisive["winner"].value_counts(normalize=True) * 100
    )

    print("\nЧастка перемог серед результативних партій:")
    print(decisive_percent.round(2))

white = pd.DataFrame({
    "rating": df["white_rating"],
    "color": "white",
    "winner": df["winner"],
    "opening": df["opening_name"]
})

black = pd.DataFrame({
    "rating": df["black_rating"],
    "color": "black",
    "winner": df["winner"],
    "opening": df["opening_name"]
})

players = pd.concat([white, black], ignore_index=True)

players["result"] = np.select(
    [
        players["winner"] == players["color"],
        players["winner"] == "draw",
        players["winner"].isin(["white", "black"])
    ],
    [1, 0.5, 0],
    default=np.nan
)

players = players.dropna(subset=["result"])

players["rating_level"] = pd.cut(
    players["rating"],
    bins=[0, 799, 1200, 1799, float("inf")],
    labels=[
        "До 800",
        "800-1200",
        "1201-1799",
        "1800+"
    ]
)

players = players.dropna(
    subset=["rating", "rating_level", "opening"]
)

def analyze_openings(level, min_games=30):

    subset = players[
        players["rating_level"] == level
    ]

    opening_stats = (
        subset.groupby("opening", observed=True)
        .agg(
            games=("result", "count"),
            score_rate=("result", "mean"),
            wins=("result", lambda x: (x == 1).sum())
        )
        .reset_index()
    )

    opening_stats = opening_stats[
        opening_stats["games"] >= min_games
    ]

    opening_stats["score_rate"] *= 100

    opening_stats = opening_stats.sort_values(
        "score_rate", ascending=False
    )

    return opening_stats


openings_800 = analyze_openings("800-1200")
print("\nНайефективніші дебюти (800-1200):")
print(openings_800.head(10).to_string(index=False))

openings_1800 = analyze_openings("1800+")
print("\nНайефективніші дебюти (1800+):")
print(openings_1800.head(10).to_string(index=False))

plt.figure(figsize=(12, 6))

sns.barplot(
    data=openings_800.head(10),
    x="score_rate",
    y="opening"
)

plt.title("Топ-10 дебютів: рейтинг 800-1200")
plt.xlabel("Частка набраних очок (%)")
plt.ylabel("Дебют")
plt.xlim(0, 100)
plt.show()
plt.figure(figsize=(12, 6))

sns.barplot(
    data=openings_1800.head(10),
    x="score_rate",
    y="opening"
)

plt.title("Топ-10 дебютів: рейтинг 1800+")
plt.xlabel("Частка набраних очок (%)")
plt.ylabel("Дебют")
plt.xlim(0, 100)
plt.show()

status_counts = df["victory_status"].value_counts(
    dropna=False
)

status_percent = (
    df["victory_status"].value_counts(normalize=True) * 100
)

print("\nСпособи завершення партій:")
print(status_counts)
print("\nВідсоток способів завершення:")
print(status_percent.round(2))

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y="victory_status",
    order=status_counts.index
)

plt.title("Способи завершення шахових партій")
plt.xlabel("Кількість партій")
plt.ylabel("Спосіб завершення")
plt.show()
plt.figure(figsize=(8, 8))

status_counts.plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Відсотковий розподіл способів завершення")
plt.ylabel("")
plt.show()
plt.figure(figsize=(10, 6))

sns.histplot(
    df["white_rating"].dropna(),
    bins=30,
    color="blue",
    label="Білі",
    alpha=0.5
)

sns.histplot(
    df["black_rating"].dropna(),
    bins=30,
    color="red",
    label="Чорні",
    alpha=0.5
)

plt.title("Розподіл рейтингів шахістів")
plt.xlabel("Рейтинг")
plt.ylabel("Кількість гравців")
plt.legend()
plt.show()

numeric_data = df[
    ["turns", "white_rating", "black_rating", "opening_ply"]
]

plt.figure(figsize=(8, 6))

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Кореляційна матриця")
plt.show()
