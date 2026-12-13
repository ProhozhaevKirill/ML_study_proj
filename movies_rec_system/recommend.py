from pathlib import Path
from zipfile import ZipFile
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def save_results(result):
    result.to_csv(ROOT / "recommendations.csv", index=False, encoding="utf-8-sig")
    top = result.loc[result.status.eq("ranked") & result.vote_count.ge(100)].head(20)
    top[["title", "genres", "score", "vote_average", "vote_count", "tmdbId"]].to_csv(
        ROOT / "top20.csv", index=False, encoding="utf-8-sig")
    print(top[["title", "score", "vote_count"]])


def main():
    parser = argparse.ArgumentParser(description="Rank movies using synopsis embeddings and TMDB ratings.",
                                     epilog="Run python main.py --knn for the original KNN experiment.")
    parser.add_argument("metadata", type=Path, nargs="?", default=ROOT / "movielens_metadata.csv.gz",
                        help="TMDB movies_metadata.csv or its zip")
    parser.add_argument("--watched", type=Path, default=next(ROOT.parent.glob("letterboxd-*/watched.csv"), None))
    args = parser.parse_args()
    rated = pd.read_csv(ROOT / "rated_movies.csv")
    train = rated.dropna(subset=["tmdb_average_rating", "letterboxd_user_rating"])
    with ZipFile(ROOT / "ml-latest-small.zip") as archive:
        movies = pd.read_csv(archive.open("ml-latest-small/movies.csv"))
        links = pd.read_csv(archive.open("ml-latest-small/links.csv"))
    catalog = movies.merge(links, how="left", on="movieId")
    data = pd.read_csv(args.metadata, usecols=["id", "overview", "vote_average", "vote_count"])
    for col in ["id", "vote_average", "vote_count"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["id"]).drop_duplicates("id")
    catalog = catalog.merge(data, how="left", left_on="tmdbId", right_on="id")
    seen = catalog.tmdbId.isin(rated.tmdb_id.dropna())
    if args.watched:
        watched = pd.read_csv(args.watched)
        names = watched.Name + " (" + watched.Year.astype("Int64").astype(str) + ")"
        titles = catalog.title.str.replace(r", (The|An|A) (?=\(\d{4}\)$)", " ", regex=True)
        articles = catalog.title.str.extract(r", (The|An|A) \(\d{4}\)$", expand=False)
        titles = (articles + " ").fillna("") + titles
        seen |= titles.str.casefold().isin(names.str.casefold())
    ready = catalog.overview.fillna("").str.strip().ne("") & catalog.vote_count.gt(0) & catalog.vote_average.notna()
    catalog["status"] = np.select([seen, ready], ["seen", "ranked"], default="missing_metadata")
    candidates = catalog.loc[ready & ~seen]
    print(len(train), catalog.status.value_counts(), flush=True)
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(MODEL)
    def embed(series):
        return encoder.encode(series.fillna("").tolist(), normalize_embeddings=True,
                              batch_size=64, show_progress_bar=False)
    scaler = StandardScaler()
    x = np.column_stack([embed(train.description), scaler.fit_transform(train[["tmdb_average_rating"]].values)])
    model = LogisticRegression(C=0.3, max_iter=1000).fit(x, train.letterboxd_user_rating >= 4)
    for start in range(0, len(candidates), 512):
        batch = candidates.iloc[start:start+512]
        features = np.column_stack([embed(batch.overview), scaler.transform(batch[["vote_average"]].values)])
        catalog.loc[batch.index, "score"] = model.predict_proba(features)[:, 1]
        print(start + len(batch), flush=True)
    result = catalog.sort_values("score", ascending=False, kind="stable")
    save_results(result)


if __name__ == "__main__":
    main()
