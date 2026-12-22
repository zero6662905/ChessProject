
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

df = pd.read_csv("../data/games_clean.csv")

print("Датасет завантажено.")
print("Кількість партій:", len(df))

if "rating_diff" not in df.columns:
    df["rating_diff"] = (
        df["white_rating"] - df["black_rating"]
    )

if "opening_cluster" in df.columns:
    opening_column = "opening_cluster"
elif "opening_eco" in df.columns:
    opening_column = "opening_eco"
else:
    raise ValueError(
        "Не знайдено opening_cluster або opening_eco!"
    )

feature_columns = [
    "white_rating",
    "black_rating",
    "rating_diff",
    "base_time",
    "increment",
    "first_move",
    opening_column,
    "rated"
]

required_columns = feature_columns + ["winner"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Відсутні колонки: {missing_columns}"
    )


X = df[feature_columns].copy()
y = df["winner"].copy()

valid_rows = (
    y.notna() &
    y.isin(["white", "black", "draw"])
)

X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].copy()

numeric_columns = [
    "white_rating",
    "black_rating",
    "rating_diff",
    "base_time",
    "increment"
]

categorical_columns = [
    "first_move",
    opening_column,
    "rated"
]

for col in numeric_columns:
    X[col] = pd.to_numeric(
        X[col], errors="coerce"
    )

for col in categorical_columns:
    X[col] = X[col].astype("str")


print("\n========== ФОРМУВАННЯ X ТА y ==========")

print("Ознаки X:", X.columns.tolist())
print("Кількість партій:", len(X))

print("\nРозподіл результатів:")
print(y.value_counts())

assert "turns" not in X.columns
assert "victory_status" not in X.columns

print("\nПеревірка Data Leakage пройдена.")


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN / TEST ==========")
print("Train:", X_train.shape)
print("Test:", X_test.shape)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numeric_columns
        ),
        (
            "cat",
            categorical_transformer,
            categorical_columns
        )
    ]
)

baseline_model = Pipeline(steps=[
    ("preprocessor", clone(preprocessor)),
    ("classifier", DecisionTreeClassifier(
        max_depth=None,
        random_state=42
    ))
])

baseline_model.fit(X_train, y_train)

baseline_train = accuracy_score(
    y_train,
    baseline_model.predict(X_train)
)

baseline_test = accuracy_score(
    y_test,
    baseline_model.predict(X_test)
)

print("\n========== DECISION TREE: MAX_DEPTH NONE ==========")

print(f"Train Accuracy: {baseline_train:.4f}")
print(f"Test Accuracy:  {baseline_test:.4f}")
print(f"Різниця: {baseline_train - baseline_test:.4f}")

if baseline_train - baseline_test > 0.1:
    print("Можливе перенавчання!")
else:
    print("Великої різниці між Train і Test не виявлено.")

min_class_count = y_train.value_counts().min()
n_splits = min(5, int(min_class_count))

if n_splits < 2:
    raise ValueError(
        "Недостатньо даних для крос-валідації."
    )

cv = StratifiedKFold(
    n_splits=n_splits,
    shuffle=True,
    random_state=42
)

tree_pipeline = Pipeline(steps=[
    ("preprocessor", clone(preprocessor)),
    ("classifier", DecisionTreeClassifier(
        random_state=42
    ))
])

param_grid = {
    "classifier__max_depth": list(range(2, 13))
}

grid_search = GridSearchCV(
    tree_pipeline,
    param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_depth = grid_search.best_params_[
    "classifier__max_depth"
]

print("\n========== ПІДБІР ГЛИБИНИ ==========")
print("Оптимальна глибина:", best_depth)
print(
    "Найкращий CV F1:",
    round(grid_search.best_score_, 4)
)

depth_results = pd.DataFrame(
    grid_search.cv_results_
)

plt.figure(figsize=(9, 5))

plt.plot(
    depth_results["param_classifier__max_depth"].astype(int),
    depth_results["mean_test_score"],
    marker="o"
)

plt.xlabel("Max Depth")
plt.ylabel("Macro F1-score")
plt.title("Підбір оптимальної глибини Decision Tree")
plt.xticks(range(2, 13))
plt.grid()
plt.tight_layout()
plt.show()

gb_preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            clone(numeric_transformer),
            numeric_columns
        ),
        (
            "cat",
            Pipeline(steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=10,
                        sparse_output=False
                    )
                )
            ]),
            categorical_columns
        )
    ]
)


models = {
    "Decision Tree": Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", DecisionTreeClassifier(
            max_depth=best_depth,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Gradient Boosting": Pipeline(steps=[
        ("preprocessor", gb_preprocessor),
        ("classifier", GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        ))
    ])
}

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nНавчання: {name}")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
        labels=model.classes_,
        multi_class="ovr",
        average="macro"
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1-score": macro_f1,
        "ROC-AUC": roc_auc
    })

    trained_models[name] = model


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1-score",
    ascending=False
).reset_index(drop=True)


print("\n========== ПОРІВНЯННЯ МОДЕЛЕЙ ==========")
print(results_df.round(4).to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nНайкраща модель:", best_model_name)

best_predictions = best_model.predict(X_test)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        best_predictions,
        zero_division=0
    )
)

class_labels = ["white", "black", "draw"]

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=class_labels
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.xlabel("Передбачений результат")
plt.ylabel("Реальний результат")
plt.title(f"Confusion Matrix — {best_model_name}")
plt.tight_layout()
plt.show()

best_classifier = best_model.named_steps["classifier"]
best_preprocessor = best_model.named_steps["preprocessor"]

if hasattr(best_classifier, "feature_importances_"):

    feature_names = (
        best_preprocessor.get_feature_names_out()
    )

    importances = best_classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    def get_original_feature(feature_name):

        name = feature_name.split("__", 1)[-1]

        for col in numeric_columns + categorical_columns:
            if name == col or name.startswith(col + "_"):
                return col

        return name

    importance_df["Original feature"] = (
        importance_df["Feature"].apply(
            get_original_feature
        )
    )

    grouped_importance = (
        importance_df.groupby("Original feature")[
            "Importance"
        ]
        .sum()
        .sort_values(ascending=False)
    )

    print("\n========== ВАЖЛИВІСТЬ ОЗНАК ==========")
    print(grouped_importance.round(4).to_string())

    plt.figure(figsize=(10, 6))

    grouped_importance.sort_values().plot(
        kind="barh"
    )

    plt.xlabel("Feature importance")
    plt.ylabel("Ознака")
    plt.title(f"Feature Importance — {best_model_name}")
    plt.tight_layout()
    plt.show()

    rating_importance = grouped_importance.get(
        "rating_diff", 0
    )

    time_importance = sum(
        grouped_importance.get(col, 0)
        for col in ["base_time", "increment"]
    )

    opening_importance = sum(
        grouped_importance.get(col, 0)
        for col in ["first_move", opening_column]
    )

    print("\n========== ГОЛОВНЕ ПИТАННЯ ==========")

    print(
        f"Різниця рейтингів: {rating_importance:.4f}"
    )

    print(
        f"Контроль часу: {time_importance:.4f}"
    )

    print(
        f"Дебют і перший хід: {opening_importance:.4f}"
    )

    group_importance = {
        "Різниця рейтингів": rating_importance,
        "Контроль часу": time_importance,
        "Дебют і перший хід": opening_importance
    }

    print(
        "Найважливіша група:",
        max(group_importance, key=group_importance.get)
    )
equal_mask = X["rating_diff"].abs() <= 50

X_equal = X.loc[equal_mask].copy()
y_equal = y.loc[equal_mask].copy()

print("Кількість партій:", len(X_equal))

print("\nРозподіл результатів:")
print(
    y_equal.value_counts(normalize=True)
    .mul(100)
    .round(2)
    .to_string()
)

if len(X_equal) == 0:

    print("Немає партій для цього експерименту.")

elif y_equal.value_counts().min() < 2:

    print("Недостатньо даних для stratified split.")

else:

    X_equal_train, X_equal_test, y_equal_train, y_equal_test = (
        train_test_split(
            X_equal,
            y_equal,
            test_size=0.2,
            random_state=42,
            stratify=y_equal
        )
    )

    equal_results = []

    for name, model_template in models.items():

        equal_model = clone(model_template)

        equal_model.fit(
            X_equal_train,
            y_equal_train
        )

        equal_pred = equal_model.predict(
            X_equal_test
        )

        equal_prob = equal_model.predict_proba(
            X_equal_test
        )

        equal_accuracy = accuracy_score(
            y_equal_test,
            equal_pred
        )

        equal_f1 = f1_score(
            y_equal_test,
            equal_pred,
            average="macro"
        )

        equal_auc = roc_auc_score(
            y_equal_test,
            equal_prob,
            labels=equal_model.classes_,
            multi_class="ovr",
            average="macro"
        )

        equal_results.append({
            "Model": name,
            "Accuracy": equal_accuracy,
            "Macro F1-score": equal_f1,
            "ROC-AUC": equal_auc
        })

    equal_results_df = pd.DataFrame(
        equal_results
    )

    print("\nРезультати для рівних суперників:")

    print(
        equal_results_df.round(4).to_string(index=False)
    )

tree_model = trained_models["Decision Tree"]

tree_classifier = tree_model.named_steps["classifier"]

tree_preprocessor = tree_model.named_steps["preprocessor"]

tree_feature_names = (
    tree_preprocessor.get_feature_names_out()
)

plt.figure(figsize=(24, 12))

plot_tree(
    tree_classifier,
    feature_names=tree_feature_names,
    class_names=[
        str(c) for c in tree_classifier.classes_
    ],
    filled=True,
    rounded=True,
    max_depth=4,
    fontsize=8
)

plt.title("Decision Tree — глибина візуалізації 4")
plt.tight_layout()
plt.show()

os.makedirs("../models", exist_ok=True)

model_path = "../models/chess_rf_model.pkl"

joblib.dump(
    best_model,
    model_path
)

print("Найкраща модель:", best_model_name)
