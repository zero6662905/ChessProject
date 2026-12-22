from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def build_opening_stats(games):

    stats = games.groupby("opening_family").agg(
        games=("id", "count"),
        avg_turns=("turns", "mean"),
        white_win_rate=("winner", lambda x: (x == "white").mean()),
        black_win_rate=("winner", lambda x: (x == "black").mean()),
        draw_rate=("winner", lambda x: (x == "draw").mean()),
        mate_rate=("victory_status", lambda x: (x == "mate").mean()),
        avg_rating=("avg_rating", "mean")
    ).reset_index()

    stats = stats[stats["games"] >= 30].copy()

    if len(stats) < 2:
        raise ValueError(
            "Недостатньо дебютів із 30 або більше партіями для кластеризації."
        )

    features = [
        "avg_turns",
        "white_win_rate",
        "black_win_rate",
        "draw_rate",
        "mate_rate",
        "avg_rating"
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(stats[features])

    n_clusters = min(4, len(stats))

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    stats["opening_style_cluster"] = kmeans.fit_predict(X_scaled)

    return stats

class ChessRecommender:
    def __init__(self, data_path=None, model_path=None):
        root = Path(__file__).resolve().parents[1]

        self.data_path = data_path or root / "data" / "games_clean.csv"

        self.games = pd.read_csv(self.data_path)

        self.opening_stats = build_opening_stats(self.games)
        
        self.model_path = model_path or root / "models" / "chess_rf_model.pkl"

        self.model = joblib.load(self.model_path)

        self.df = self.games.copy()

        self._prepare_data()

    def _prepare_data(self):

        required = [
            "white_rating",
            "black_rating",
            "winner",
            "opening_name"
        ]

        missing = [c for c in required if c not in self.df.columns]

        if missing:
            raise ValueError(f"У датасеті відсутні колонки: {missing}")

        if "rating_diff" not in self.df.columns:
            self.df["rating_diff"] = (
                self.df["white_rating"] - self.df["black_rating"]
            )

        if "avg_rating" not in self.df.columns:
            self.df["avg_rating"] = (
                self.df["white_rating"] + self.df["black_rating"]
            ) / 2

        if "opening_family" not in self.df.columns:
            self.df["opening_family"] = (
                self.df["opening_name"]
                .astype(str)
                .str.split(r"[:|]", regex=True)
                .str[0]
                .str.strip()
            )

        if "first_move" not in self.df.columns:
            self.df["first_move"] = (
                self.df["moves"]
                .fillna("")
                .astype(str)
                .str.split()
                .str[0]
            )

        if "opening_cluster" not in self.df.columns:
            raise ValueError(
                "Немає opening_cluster. Спочатку запусти Feature Engineering."
            )

        opening_mapping = self.opening_stats[
            ["opening_family", "opening_style_cluster"]
        ].drop_duplicates()

        self.df = self.df.merge(
            opening_mapping,
            on="opening_family",
            how="left"
        )

        if "base_time" not in self.df.columns:
            self.df["base_time"] = 10

        if "increment" not in self.df.columns:
            self.df["increment"] = 0

        self.df["avg_rating"] = pd.to_numeric(
            self.df["avg_rating"], errors="coerce"
        )

        self.df["white_rating"] = pd.to_numeric(
            self.df["white_rating"], errors="coerce"
        )

        self.df["black_rating"] = pd.to_numeric(
            self.df["black_rating"], errors="coerce"
        )

        self.df = self.df.dropna(
            subset=["avg_rating", "winner", "opening_family"]
        )

        self.df["winner"] = (
            self.df["winner"].astype(str).str.lower().str.strip()
        )

        self.df = self.df[
            self.df["winner"].isin(["white", "black", "draw"])
        ].copy()

    def get_style_clusters(self):

        stats = self.df.copy()

        stats["is_mate"] = (
            stats["victory_status"]
            .astype(str)
            .str.lower()
            .eq("mate")
            if "victory_status" in stats.columns
            else False
        )

        profiles = stats.groupby("opening_style_cluster").agg(
            avg_turns=("turns", "mean"),
            mate_rate=("is_mate", "mean"),
            games_count=("winner", "count")
        )

        if profiles.empty:
            return {}

        profiles["aggression_score"] = (
            profiles["mate_rate"] - (
                profiles["avg_turns"] / profiles["avg_turns"].max()
            ) * 0.25
        )

        ordered = profiles.sort_values("aggression_score")

        clusters = list(ordered.index)

        result = {}

        if len(clusters) == 1:
            result["агресивний"] = clusters[0]
            result["спокійний"] = clusters[0]
        else:
            result["спокійний"] = clusters[0]
            result["агресивний"] = clusters[-1]

        return result

    def _opening_statistics(self, player_rating, color):

        color = color.lower()

        if color not in ["white", "black"]:
            raise ValueError("Колір має бути white або black.")

        rating_range = 200

        data = self.df[
            (self.df["avg_rating"] >= player_rating - rating_range)
            & (self.df["avg_rating"] <= player_rating + rating_range)
        ].copy()

        if len(data) < 30:
            data = self.df.copy()
            data["rating_distance"] = (
                data["avg_rating"] - player_rating
            ).abs()

            data = data.nsmallest(
                min(1000, len(data)),
                "rating_distance"
            )

        data["is_win"] = data["winner"].eq(color)

        stats = data.groupby("opening_family").agg(
            games_count=("winner", "count"),
            win_rate=("is_win", "mean"),
            first_move=("first_move", lambda x: (
                x.dropna().mode().iloc[0]
                if not x.dropna().mode().empty else "Невідомо"
            )),
            opening_cluster=("opening_cluster", lambda x: (
                x.dropna().mode().iloc[0]
                if not x.dropna().mode().empty else 0
            )),
            style_cluster=("opening_style_cluster", lambda x: (
                x.dropna().mode().iloc[0]
                if not x.dropna().mode().empty else None
            ))
        ).reset_index()

        return stats

    def recommend_openings(
        self,
        player_rating,
        color,
        style,
        top_n=5
    ):

        style = style.lower().strip()

        style_clusters = self.get_style_clusters()

        if style not in style_clusters:
            raise ValueError(
                "Стиль має бути 'агресивний' або 'спокійний'."
            )

        target_cluster = style_clusters[style]

        stats = self._opening_statistics(player_rating, color)

        stats = stats[
            stats["style_cluster"] == target_cluster
        ].copy()

        if stats.empty:
            raise ValueError(
                "Для цього стилю не знайдено дебютів. "
                "Перевір наявність даних у кластерах Етапу 4."
            )

        for min_games in (10, 5):
            filtered = stats[stats["games_count"] >= min_games]
            if len(filtered) >= top_n:
                stats = filtered
                break
        else:
            filtered = stats[stats["games_count"] >= 10]
            if not filtered.empty:
                stats = filtered

        stats = stats.sort_values(
            by=["win_rate", "games_count"],
            ascending=[False, False]
        )

        recommendations = stats.head(top_n).copy()

        results = []

        for _, opening in recommendations.iterrows():
            prediction = self.predict_match(
                white_rating=player_rating,
                black_rating=player_rating,
                base_time=10,
                increment=0,
                opening_name=opening["opening_family"]
            )

            user_win_probability = prediction[color]

            results.append({
                "opening": opening["opening_family"],
                "first_move": opening["first_move"],
                "historical_win_rate": opening["win_rate"],
                "games_count": int(opening["games_count"]),
                "model_win_probability": user_win_probability
            })

        return results

    def _get_opening_features(self, opening_name):

        matches = self.df[
            self.df["opening_family"].astype(str).str.lower()
            == str(opening_name).lower()
        ]

        if matches.empty:
            matches = self.df[
                self.df["opening_name"].astype(str).str.lower()
                .str.contains(str(opening_name).lower(), regex=False)
            ]

        if matches.empty:
            raise ValueError(
                f"Дебют '{opening_name}' не знайдено в датасеті."
            )

        row = matches.iloc[0]

        first_move = matches["first_move"].dropna().mode()
        opening_cluster = matches["opening_cluster"].dropna().mode()

        return {
            "first_move": (
                first_move.iloc[0] if not first_move.empty else "Unknown"
            ),
            "opening_cluster": (
                opening_cluster.iloc[0]
                if not opening_cluster.empty else 0
            )
        }

    def predict_match(
        self,
        white_rating,
        black_rating,
        base_time,
        increment,
        opening_name
    ):

        opening_features = self._get_opening_features(opening_name)

        rating_diff = white_rating - black_rating

        input_data = pd.DataFrame([{
            "white_rating": white_rating,
            "black_rating": black_rating,
            "rating_diff": rating_diff,
            "base_time": base_time,
            "increment": increment,
            "first_move": str(opening_features["first_move"]),
            "opening_cluster": str(int(opening_features["opening_cluster"])),
            "rated": str(True)
        }])

        # Беремо саме ті колонки, на яких навчався Pipeline.
        expected_columns = list(self.model.feature_names_in_)
        input_data = input_data[expected_columns]

        probabilities = self.model.predict_proba(input_data)[0]
        classes = self.model.named_steps["classifier"].classes_

        result = {
            "white": 0.0,
            "black": 0.0,
            "draw": 0.0
        }

        for class_name, probability in zip(classes, probabilities):
            result[str(class_name).lower()] = float(probability)

        return result