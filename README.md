# Movie Recommendation System

A content-based movie recommender that finds films with similar genres using **TF-IDF** and **cosine similarity**. It also supports filtering movies by one or more exact genres.

## Features
- Recommend similar movies from a title entered by the user
- Display similarity scores and genre information
- Search for movies matching multiple genres
- Case-insensitive title lookup with suggestions for close matches
- Uses sparse TF-IDF features and computes one similarity row at a time to keep memory use practical

## Dataset
This project expects the MovieLens `movies.csv` file (columns: `movieId`, `title`, and `genres`). The original ZIP contains a 9,742-row dataset, but the CSV has not yet been added to this GitHub repository. Upload `movies.csv` from the original project ZIP into the repository root before running the app. Alternatively, keep it elsewhere and provide its path with `--data`.

## Setup
1. Install Python 3.9 or newer.
2. Clone this repository and open its folder.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run:

```bash
python movie_recommendation.py
```

If the dataset is stored elsewhere:

```bash
python movie_recommendation.py --data /path/to/movies.csv
```

## How it works
1. Movie genre labels are converted from pipe-separated values into text.
2. TF-IDF converts each movie's genre text into a sparse feature vector.
3. Cosine similarity measures how close the selected movie's genre vector is to the other movie vectors.
4. The selected movie itself is excluded, and the highest-scoring matches are returned.

## Limitations
- Recommendations are based on genre similarity only, not plot, cast, user ratings, or viewing history.
- Movies with identical genre combinations can receive identical similarity scores.
- This is a content-based educational project, not a personalized collaborative-filtering system.

## License
MIT. See [LICENSE](LICENSE).
