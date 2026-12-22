import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("../data/games_clean.csv")

df["turns"] = pd.to_numeric(df["turns"], errors="coerce")
df["avg_rating"] = pd.to_numeric(
    df["avg_rating"], errors="coerce"
)

df["winner"] = (
    df["winner"].astype(str).str.lower().str.strip()
)

df["victory_status"] = (
    df["victory_status"].astype(str).str.lower().str.strip()
)

df = df[
    df["opening_family"].notna() &
    (df["opening_family"] != "Unknown")
].copy()

opening_profiles = []

for opening, group in df.groupby("opening_family"):

    games = len(group)

    valid_winners = group[
        group["winner"].isin(["white", "black", "draw"])
    ]

    total_results = len(valid_winners)

    if total_results == 0:
        continue

    white_win_rate = (
        (valid_winners["winner"] == "white").sum()
        / total_results * 100
    )

    black_win_rate = (
        (valid_winners["winner"] == "black").sum()
        / total_results * 100
    )

    draw_rate = (
        (valid_winners["winner"] == "draw").sum()
        / total_results * 100
    )

    mate_rate = (
        (group["victory_status"] == "mate").sum()
        / games * 100
    )

    avg_turns = group["turns"].mean()

    avg_rating = group["avg_rating"].mean()

    opening_profiles.append({
        "opening_family": opening,
        "games": games,
        "avg_turns": avg_turns,
        "white_win_rate": white_win_rate,
        "black_win_rate": black_win_rate,
        "draw_rate": draw_rate,
        "mate_rate": mate_rate,
        "avg_rating": avg_rating
    })


opening_stats = pd.DataFrame(opening_profiles)

opening_stats = opening_stats[
    opening_stats["games"] >= 30
].copy()

opening_stats = opening_stats.dropna(
    subset=[
        "avg_turns",
        "white_win_rate",
        "black_win_rate",
        "draw_rate",
        "mate_rate",
        "avg_rating"
    ]
)

opening_stats = opening_stats.reset_index(drop=True)

features = [
    "avg_turns",
    "white_win_rate",
    "black_win_rate",
    "draw_rate",
    "mate_rate",
    "avg_rating"
]

X = opening_stats[features]

if len(opening_stats) < 3:
    raise ValueError(
        "Недостатньо дебютів для кластеризації. "
        "Зменш мінімальну кількість партій."
    )

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

max_clusters = min(8, len(opening_stats) - 1)

inertias = []

for k in range(2, max_clusters + 1):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    inertias.append(model.inertia_)

plt.figure(figsize=(9, 6))

plt.plot(
    range(2, max_clusters + 1),
    inertias,
    marker="o",
    linewidth=2
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.xticks(range(2, max_clusters + 1))
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

N_CLUSTERS = min(4, len(opening_stats))

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

opening_stats["opening_style_cluster"] = (
    kmeans.fit_predict(X_scaled)
)

cluster_profiles = (
    opening_stats.groupby("opening_style_cluster")
    .agg(
        openings=("opening_family", "count"),
        total_games=("games", "sum"),
        avg_turns=("avg_turns", "mean"),
        white_win_rate=("white_win_rate", "mean"),
        black_win_rate=("black_win_rate", "mean"),
        draw_rate=("draw_rate", "mean"),
        mate_rate=("mate_rate", "mean"),
        avg_rating=("avg_rating", "mean")
    )
    .round(2)
)

overall = opening_stats[features].mean()

def interpret_cluster(row):

    if (
        row["mate_rate"] > overall["mate_rate"]
        and row["avg_turns"] < overall["avg_turns"]
    ):
        return "Агресивні атакувальні"

    elif (
        row["avg_turns"] > overall["avg_turns"]
        and row["draw_rate"] > overall["draw_rate"]
    ):
        return "Довгі позиційні"

    elif (
        abs(
            row["white_win_rate"] - row["black_win_rate"]
        ) < 5
        and row["draw_rate"] > overall["draw_rate"]
    ):
        return "Класичні збалансовані"

    elif row["avg_rating"] < overall["avg_rating"]:
        return "Любительські"

    else:
        return "Змішані універсальні"


cluster_profiles["cluster_name"] = cluster_profiles.apply(
    interpret_cluster,
    axis=1
)

plt.figure(figsize=(12, 8))

for cluster in sorted(
    opening_stats["opening_style_cluster"].unique()
):

    cluster_data = opening_stats[
        opening_stats["opening_style_cluster"] == cluster
    ]

    cluster_name = cluster_profiles.loc[
        cluster, "cluster_name"
    ]

    plt.scatter(
        cluster_data["avg_turns"],
        cluster_data["mate_rate"],
        label=f"Cluster {cluster}: {cluster_name}",
        alpha=0.7,
        s=65
    )

    center_x = cluster_data["avg_turns"].mean()
    center_y = cluster_data["mate_rate"].mean()

    plt.scatter(
        center_x,
        center_y,
        marker="X",
        s=200,
        edgecolors="black"
    )

plt.title(
    "Opening Clusters: Average Turns vs Mate Rate",
    fontsize=15
)

plt.xlabel("Average game duration (half-moves)")
plt.ylabel("Mate rate (%)")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

for cluster in sorted(
    opening_stats["opening_style_cluster"].unique()
):

    cluster_data = opening_stats[
        opening_stats["opening_style_cluster"] == cluster
    ]

    cluster_name = cluster_profiles.loc[
        cluster, "cluster_name"
    ]

print("\n========== ПАСПОРТИ ДЕБЮТІВ ==========")
print(opening_stats.round(2).to_string(index=False))
print("\n========== ПРОФІЛІ КЛАСТЕРІВ ==========")
print(cluster_profiles.round(2).to_string(index=False))
