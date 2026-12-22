import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

df = pd.read_csv("../data/games_clean.csv")

df["rating_diff"] = (
    df["white_rating"] - df["black_rating"]
).astype("int64")

df["avg_rating"] = (
    df["white_rating"] + df["black_rating"]
) / 2

def get_rating_tier(rating):

    if rating < 1200:
        return "Beginner"

    elif rating < 1600:
        return "Intermediate"

    elif rating <= 2000:
        return "Advanced"

    else:
        return "Master"


df["rating_tier"] = df["avg_rating"].apply(get_rating_tier)


time_parts = df["increment_code"].str.extract(
    r"^\s*(\d+)\s*\+\s*(\d+)\s*$"
)

df["base_time"] = pd.to_numeric(
    time_parts[0], errors="coerce"
).astype("Int64")

df["increment"] = pd.to_numeric(
    time_parts[1], errors="coerce"
).astype("Int64")


def get_time_control(row):

    if pd.isna(row["base_time"]) or pd.isna(row["increment"]):
        return "Unknown"

    total_seconds = (
        row["base_time"] * 60 +
        row["increment"] * 40
    )

    if total_seconds < 180:
        return "Bullet"

    elif total_seconds < 480:
        return "Blitz"

    elif total_seconds < 1500:
        return "Rapid"

    else:
        return "Classical"


df["time_control"] = df.apply(get_time_control, axis=1)


def get_opening_family(opening):

    if pd.isna(opening) or opening == "Unknown":
        return "Unknown"

    return re.split(r"[:|]", opening, maxsplit=1)[0].strip()


df["opening_family"] = df["opening_name"].apply(
    get_opening_family
)

def get_first_move(moves):

    if pd.isna(moves) or not moves.strip():
        return "Unknown"

    tokens = moves.strip().split()

    for token in tokens:

        token = re.sub(r"^\d+\.(?:\.\.)?", "", token)

        if token:
            return token

    return "Unknown"


df["first_move"] = df["moves"].apply(get_first_move)

N_CLUSTERS = 10

df["opening_cluster"] = -1

known_mask = df["opening_family"] != "Unknown"

opening_text = df.loc[known_mask, "opening_family"]

unique_openings = opening_text.nunique()

if unique_openings >= 2:

    vectorizer = TfidfVectorizer()

    opening_vectors = vectorizer.fit_transform(opening_text)

    n_clusters = min(N_CLUSTERS, unique_openings)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    df.loc[known_mask, "opening_cluster"] = (
        kmeans.fit_predict(opening_vectors)
    )

elif unique_openings == 1:

    df.loc[known_mask, "opening_cluster"] = 0

df["opening_cluster"] = df["opening_cluster"].astype("int64")

df.to_csv("../data/games_clean.csv", index=False)
