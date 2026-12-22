import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("../data/games_clean.csv")

required_columns = [
    "winner",
    "rating_diff",
    "rating_tier",
    "victory_status",
    "opening_family",
    "first_move",
    "turns"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Відсутні колонки: {missing_columns}. "
        "Спочатку запусти 02_feature_engineering."
    )

df["winner"] = df["winner"].astype(str).str.lower().str.strip()
df["victory_status"] = (
    df["victory_status"].astype(str).str.lower().str.strip()
)

valid_winners = ["white", "black", "draw"]

outcomes = df[df["winner"].isin(valid_winners)]

winner_counts = (
    outcomes["winner"]
    .value_counts()
    .reindex(valid_winners, fill_value=0)
)

winner_percentages = (
    winner_counts / winner_counts.sum() * 100
)

plt.figure(figsize=(9, 6))

bars = plt.bar(
    ["White wins", "Black wins", "Draws"],
    winner_percentages.values
)

plt.title("Distribution of Game Outcomes", fontsize=15)
plt.xlabel("Game outcome")
plt.ylabel("Percentage (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, winner_percentages.values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.1f}%",
        ha="center"
    )

plt.tight_layout()
plt.show()

rating_df = df[
    (df["rating_diff"] >= -400) &
    (df["rating_diff"] <= 400) &
    (df["winner"].isin(valid_winners))
].copy()

rating_df["white_win"] = (
    rating_df["winner"] == "white"
).astype(int)

rating_bins = np.arange(-400, 401, 50)

rating_df["rating_group"] = pd.cut(
    rating_df["rating_diff"],
    bins=rating_bins,
    include_lowest=True
)

rating_stats = (
    rating_df.groupby("rating_group", observed=False)
    .agg(
        white_win_probability=("white_win", "mean"),
        games=("white_win", "count")
    )
    .reset_index()
)

rating_stats["white_win_probability"] *= 100

rating_stats["rating_center"] = rating_stats["rating_group"].apply(
    lambda interval: interval.mid
)

rating_stats = rating_stats[
    rating_stats["games"] >= 20
]

plt.figure(figsize=(11, 6))

plt.plot(
    rating_stats["rating_center"],
    rating_stats["white_win_probability"],
    marker="o",
    linewidth=2
)

plt.axvline(0, linestyle="--", alpha=0.6)

plt.title(
    "White Win Probability Depending on Rating Difference",
    fontsize=14
)

plt.xlabel("Rating difference (White - Black)")
plt.ylabel("White win probability (%)")
plt.xticks(rating_bins)
plt.ylim(0, 100)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

tiers = ["Beginner", "Master"]

endings = ["mate", "resign", "outoftime"]

tier_df = df[df["rating_tier"].isin(tiers)].copy()

ending_stats = pd.DataFrame(index=tiers)

for tier in tiers:

    tier_games = tier_df[tier_df["rating_tier"] == tier]

    percentages = (
        tier_games["victory_status"]
        .value_counts(normalize=True) * 100
    )

    ending_stats.loc[tier, endings] = [
        percentages.get(ending, 0)
        for ending in endings
    ]

ax = ending_stats.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.7
)

ax.set_title(
    "Game Endings: Beginners vs Masters",
    fontsize=15
)

ax.set_xlabel("Rating tier")
ax.set_ylabel("Percentage of all games (%)")
ax.set_xticklabels(tiers, rotation=0)
ax.legend(title="Victory status")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

opening_df = df[
    (df["opening_family"] != "Unknown") &
    (df["winner"].isin(["white", "black"]))
].copy()

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax, side in zip(axes, ["white", "black"]):

    side_openings = (
        opening_df[opening_df["winner"] == side]
        ["opening_family"]
        .value_counts()
        .head(10)
        .sort_values()
    )

    if len(side_openings) == 0:
        ax.text(0.5, 0.5, "No data", ha="center")
        continue

    side_openings.plot(
        kind="barh",
        ax=ax
    )

    ax.set_title(f"Most Common Openings in {side.title()} Wins")
    ax.set_xlabel("Number of games")
    ax.set_ylabel("Opening family")
    ax.grid(axis="x", alpha=0.3)

plt.suptitle(
    "Top 10 Opening Families in Wins by Side",
    fontsize=15
)

plt.tight_layout()
plt.show()

opening_success = (
    opening_df.groupby("opening_family")
    .agg(
        games=("winner", "count"),
        white_wins=("winner", lambda x: (x == "white").sum()),
        black_wins=("winner", lambda x: (x == "black").sum())
    )
    .reset_index()
)

opening_success = opening_success[
    opening_success["games"] >= 50
].copy()

opening_success["white_win_rate"] = (
    opening_success["white_wins"] /
    opening_success["games"] * 100
)

opening_success["black_win_rate"] = (
    opening_success["black_wins"] /
    opening_success["games"] * 100
)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

success_sides = [
    ("white_win_rate", "White", "white"),
    ("black_win_rate", "Black", "black")
]

for ax, (column, side, win_column) in zip(axes, success_sides):

    top_openings = (
        opening_success
        .sort_values(column, ascending=False)
        .head(10)
        .sort_values(column)
    )

    if len(top_openings) == 0:
        ax.text(0.5, 0.5, "No data with at least 50 games",
                ha="center")
        continue

    ax.barh(
        top_openings["opening_family"],
        top_openings[column]
    )

    ax.set_title(f"Top 10 Openings for {side}")
    ax.set_xlabel("Win rate (%)")
    ax.set_ylabel("Opening family")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.3)

plt.suptitle(
    "Most Successful Opening Families (Minimum 50 Games)",
    fontsize=15
)

plt.tight_layout()
plt.show()

moves_to_analyze = ["e4", "d4", "Nf3", "c4"]

first_move_df = df[
    df["first_move"].isin(moves_to_analyze) &
    df["winner"].isin(valid_winners)
].copy()

first_move_stats = (
    first_move_df.groupby("first_move")
    .agg(
        games=("turns", "count"),
        avg_turns=("turns", "mean"),
        white_wins=("winner", lambda x: (x == "white").sum()),
        black_wins=("winner", lambda x: (x == "black").sum()),
        draws=("winner", lambda x: (x == "draw").sum())
    )
    .reindex(moves_to_analyze)
    .dropna(subset=["avg_turns"])
)

first_move_stats["white_win_rate"] = (
    first_move_stats["white_wins"] /
    first_move_stats["games"] * 100
)

first_move_stats["black_win_rate"] = (
    first_move_stats["black_wins"] /
    first_move_stats["games"] * 100
)

first_move_stats["draw_rate"] = (
    first_move_stats["draws"] /
    first_move_stats["games"] * 100
)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].bar(
    first_move_stats.index,
    first_move_stats["avg_turns"]
)

axes[0].set_title("Average Game Duration by First Move")
axes[0].set_xlabel("First move")
axes[0].set_ylabel("Average number of half-moves")
axes[0].grid(axis="y", alpha=0.3)

first_move_stats[
    ["white_win_rate", "black_win_rate", "draw_rate"]
].plot(
    kind="bar",
    ax=axes[1],
    width=0.7
)

axes[1].set_title("Game Outcomes by First Move")
axes[1].set_xlabel("First move")
axes[1].set_ylabel("Percentage (%)")
axes[1].set_ylim(0, 100)
axes[1].legend(
    ["White wins", "Black wins", "Draws"]
)
axes[1].grid(axis="y", alpha=0.3)
axes[1].tick_params(axis="x", rotation=0)

plt.suptitle(
    "Influence of White's First Move",
    fontsize=15
)

plt.tight_layout()
plt.show()