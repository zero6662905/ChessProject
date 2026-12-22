from src.recommender import ChessRecommender

recommender = ChessRecommender()

def read_number(message, minimum=0):
    while True:
        try:
            value = float(input(message))

            if value < minimum:
                print(f"Значення має бути не менше {minimum}.")
                continue

            return value

        except ValueError:
            print("Введи коректне число.")


def read_time_control():
    while True:
        value = input(
            "Введи контроль часу у форматі 10+5: "
        ).strip()

        try:
            base, increment = value.split("+")
            base = float(base)
            increment = float(increment)

            if base <= 0 or increment < 0:
                raise ValueError

            return base, increment

        except ValueError:
            print("Неправильний формат. Наприклад: 10+5 або 15+10.")


def show_recommendations(recommender):
    print("\n=== РЕКОМЕНДАТОР ДЕБЮТІВ ===")

    rating = read_number("Твій рейтинг: ", 1)

    while True:
        color = input("Колір (white / black): ").lower().strip()

        if color in ["white", "black"]:
            break

        print("Введи white або black.")

    print("\nДоступні стилі:")
    print("1. Агресивний")
    print("2. Спокійний")

    style_choice = input("Обери стиль (1/2): ").strip()

    if style_choice == "1":
        style = "агресивний"
    elif style_choice == "2":
        style = "спокійний"
    else:
        print("Невідомий вибір.")
        return

    try:
        recommendations = recommender.recommend_openings(
            player_rating=rating,
            color=color,
            style=style,
            top_n=5
        )

        print("\n=== ТОП-5 РЕКОМЕНДОВАНИХ ДЕБЮТІВ ===")

        for i, opening in enumerate(recommendations, start=1):
            print(f"\n{i}. {opening['opening']}")
            print(f"   Типовий перший хід: {opening['first_move']}")
            print(
                f"   Історичний вінрейт: "
                f"{opening['historical_win_rate']:.1%}"
            )
            print(f"   Кількість партій: {opening['games_count']}")
            print(
                f"   Прогноз перемоги для тебе: "
                f"{opening['model_win_probability']:.1%}"
            )

    except ValueError as error:
        print(f"\nПомилка: {error}")


def show_match_predictor(recommender):

    white_rating = read_number("Рейтинг білих: ", 1)
    black_rating = read_number("Рейтинг чорних: ", 1)

    base_time, increment = read_time_control()

    openings = sorted(
        recommender.df["opening_family"]
        .dropna()
        .astype(str)
        .unique()
    )

    print("\nДоступні дебюти:")

    for i, opening in enumerate(openings, start=1):
        print(f"{i}. {opening}")

    while True:
        try:
            choice = int(input("\nНомер дебюту: "))

            if 1 <= choice <= len(openings):
                opening_name = openings[choice - 1]
                break

            print("Немає такого номера.")

        except ValueError:
            print("Введи номер дебюту.")

    try:
        result = recommender.predict_match(
            white_rating=white_rating,
            black_rating=black_rating,
            base_time=base_time,
            increment=increment,
            opening_name=opening_name
        )

        print("\n=== ПРОГНОЗ РЕЗУЛЬТАТУ ===")
        print(f"Дебют: {opening_name}")
        print(f"Білі:  {result['white']:.1%}")
        print(f"Чорні: {result['black']:.1%}")
        print(f"Нічия: {result['draw']:.1%}")

    except ValueError as error:
        print(f"\nПомилка: {error}")


def main():
    try:
        recommender = ChessRecommender()
    except Exception as error:
        print(f"Не вдалося завантажити модель або дані: {error}")
        return

    while True:
        print("\n" + "=" * 45)
        print("             CHESS ADVISOR")
        print("=" * 45)

        print("1. Рекомендатор дебютів")
        print("2. Прогнозатор матчу")
        print("0. Вихід")

        choice = input("\nОбери дію: ").strip()

        if choice == "1":
            show_recommendations(recommender)

        elif choice == "2":
            show_match_predictor(recommender)

        elif choice == "0":
            print("Роботу програми завершено.")
            break

        else:
            print("Невірний вибір.")


if __name__ == "__main__":
    main()