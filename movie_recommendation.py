"""Content-based movie recommendations using genre similarity."""

from pathlib import Path
import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).with_name("movies.csv")


class MovieRecommender:
    def __init__(self, data_path=DATA_PATH):
        self.movies = pd.read_csv(data_path)
        required = {"title", "genres"}
        missing = required.difference(self.movies.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
        self.movies = self.movies.dropna(subset=["title", "genres"]).copy()
        self.movies["title"] = self.movies["title"].astype(str).str.strip()
        self.movies["genres"] = self.movies["genres"].astype(str)
        self.movies = self.movies[self.movies["title"] != ""].reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)\\b\\w+\\b")
        self.genre_matrix = self.vectorizer.fit_transform(self.movies["genres"].str.replace("|", " ", regex=False))

    def recommend(self, title, limit=10):
        matches = self.movies.index[self.movies["title"].str.casefold() == title.strip().casefold()].tolist()
        if not matches:
            suggestions = self.movies[self.movies["title"].str.contains(title, case=False, na=False)]["title"].head(5)
            hint = ", ".join(suggestions.tolist()) or "No close title matches found."
            raise ValueError(f"Movie '{title}' was not found. Suggestions: {hint}")
        movie_index = matches[0]
        scores = cosine_similarity(self.genre_matrix[movie_index], self.genre_matrix).ravel()
        ranked = scores.argsort()[::-1]
        ranked = [i for i in ranked if i != movie_index][:limit]
        results = self.movies.iloc[ranked][["title", "genres"]].copy()
        results.insert(0, "similarity", scores[ranked].round(3))
        return results.reset_index(drop=True)

    def by_genre(self, genres, limit=20):
        requested = [g.strip().casefold() for g in genres if g.strip()]
        if not requested:
            raise ValueError("Enter at least one genre.")
        genre_sets = self.movies["genres"].str.casefold().str.split("|")
        mask = genre_sets.apply(lambda values: all(g in values for g in requested))
        return self.movies.loc[mask, ["title", "genres"]].head(limit).reset_index(drop=True)

    def available_genres(self):
        return sorted({g for row in self.movies["genres"] for g in row.split("|") if g and g != "(no genres listed)"})


def main():
    parser = argparse.ArgumentParser(description="Recommend movies by genre similarity.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to movies.csv")
    args = parser.parse_args()
    try:
        recommender = MovieRecommender(args.data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Loaded {len(recommender.movies):,} movies.")
    print("1. Get similar movie recommendations")
    print("2. Find movies by genre")
    choice = input("Choose an option (1 or 2): ").strip()
    try:
        if choice == "1":
            title = input("Enter a movie title (e.g. Toy Story (1995)): ").strip()
            count = input("Number of recommendations [10]: ").strip()
            results = recommender.recommend(title, int(count) if count else 10)
            print("\nRecommended movies:")
            print(results.to_string(index=False))
        elif choice == "2":
            print("Available genres:", ", ".join(recommender.available_genres()))
            raw = input("Enter genres separated by commas (e.g. Animation,Children): ")
            results = recommender.by_genre(raw.split(","))
            print("\nMatching movies:")
            print(results.to_string(index=False) if not results.empty else "No movies matched those genres.")
        else:
            print("Please choose 1 or 2.")
    except (ValueError, TypeError) as exc:
        print(f"Error: {exc}")


if __name__ == "__main__":
    main()
