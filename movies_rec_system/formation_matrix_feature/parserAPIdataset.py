import argparse
import csv
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

# python -X utf8 .\movies_rec_system\formation_matrix_feature\parserAPIdataset.py --doh --output .\rated_movies.csv

TMDB_BASE_URL = "https://api.themoviedb.org/3"
BATCH_SIZE = 25
RATINGS_PATH = (
    Path(__file__).resolve().parents[2]
    / "letterboxd-gingerflaneur-2026-12-03-05-08-utc"
    / "ratings.csv"
)


def tmdb_get(path, api_key, *, doh=False, **params):
    query = urlencode({"api_key": api_key, **params})
    url = f"{TMDB_BASE_URL}{path}?{query}"
    if doh:
        result = subprocess.run(
            ["curl.exe", "-q", "--silent", "--show-error", "--fail",
             "--max-time", "20", "--retry", "2",
             "--doh-url", "https://cloudflare-dns.com/dns-query",
             "--config", "-"],
            input=f'url = "{url}"\n'.encode("ascii"),
            capture_output=True,
        )
        if result.returncode:
            message = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"TMDB request failed: {message.replace(api_key, '[redacted]')}")
        return json.loads(result.stdout)
    with urlopen(url, timeout=20) as response:
        return json.load(response)


def find_movie_id(title, year, request):
    response = request(
        "/search/movie", query=title,
        primary_release_year=year, language="en-US",
    )
    matches = [
        movie["id"]
        for movie in response["results"]
        if movie.get("release_date", "")[:4] == year
        and title.casefold() in {
            movie.get("title", "").casefold(),
            movie.get("original_title", "").casefold(),
        }
    ]
    return matches[0] if len(matches) == 1 else None


def build_movie_features(
    ratings_path=RATINGS_PATH, *, api_key, limit=None, doh=False, progress=False,
    completed=(), save_movie=None,
):
    """Return feature dictionaries keyed by the Letterboxd film URI."""
    movies = {}
    request = partial(tmdb_get, api_key=api_key, doh=True) if doh else partial(
        tmdb_get, api_key=api_key
    )
    with Path(ratings_path).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if limit is not None and len(movies) >= limit:
                break
            if not row["Rating"].strip():
                continue
            uri = row["Letterboxd URI"]
            if uri in completed or uri in movies:
                continue

            title = row["Name"].strip()
            year = row["Year"].strip()
            tmdb_id = find_movie_id(title, year, request)
            details = {}
            countries = []
            description = None
            if tmdb_id is not None:
                path = f"/movie/{tmdb_id}"
                details = request(
                    path, language="en-US", append_to_response="credits"
                )
                countries = [
                    country["iso_3166_1"]
                    for country in details.get("production_countries", [])
                ]
                english_overview = (details.get("overview") or "").strip()
                description = english_overview or None
                if "RU" in countries or not english_overview:
                    russian = request(path, language="ru-RU")
                    russian_overview = (russian.get("overview") or "").strip()
                    description = russian_overview or description

            credits = details.get("credits", {})
            runtime = details.get("runtime")
            release_year = (details.get("release_date") or year)[:4]
            movies[uri] = {
                "title": title,
                "tmdb_id": tmdb_id,
                "duration_seconds": runtime if runtime else None,
                "directors": [
                    person["name"] for person in credits.get("crew", [])
                    if person["job"] == "Director"
                ],
                "countries": countries,
                "main_actors": [
                    actor["name"] for actor in credits.get("cast", [])[:5]
                ],
                "description": description,
                "tmdb_average_rating": (
                    details.get("vote_average") if details.get("vote_count") else None
                ),
                "letterboxd_user_rating": float(row["Rating"]),
                "release_year": int(release_year) if release_year else None,
            }
            if save_movie is not None:
                save_movie(uri, movies[uri])
            if progress and (len(movies) == 1 or len(movies) % 10 == 0):
                print(f"Processed {len(movies)} rated films", file=sys.stderr, flush=True)
    return movies


def export_movie_csv(path, ratings_path, *, api_key, limit, doh):
    columns = [
        "letterboxd_uri", "title", "tmdb_id", "duration_seconds", "directors",
        "countries", "main_actors", "description", "tmdb_average_rating",
        "letterboxd_user_rating", "release_year",
    ]
    existing = path.exists() and path.stat().st_size > 0
    completed = set()
    if existing:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != columns:
                raise RuntimeError("Existing CSV has different columns. Use a new output path.")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise RuntimeError("Existing CSV has an incomplete row. Repair it before resuming.")
                completed.add(row["letterboxd_uri"])
        print(f"Resuming with {len(completed)} films already saved", file=sys.stderr)

    with Path(ratings_path).open(encoding="utf-8-sig", newline="") as file:
        rated_uris = {
            row["Letterboxd URI"] for row in csv.DictReader(file) if row["Rating"].strip()
        }
    initial_count = len(rated_uris & completed)
    remaining = len(rated_uris) - initial_count
    to_export = remaining if limit is None else min(remaining, limit)
    exported = {}

    def show_progress():
        done = initial_count + len(exported)
        total = len(rated_uris)
        filled = 30 * done // total if total else 30
        bar = "#" * filled + "-" * (30 - filled)
        print(f"\r[{bar}] {done}/{total}", end="", file=sys.stderr, flush=True)

    encoding = "utf-8" if existing else "utf-8-sig"
    with path.open("a", encoding=encoding, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if not existing:
            writer.writeheader()

        def save_movie(uri, movie):
            row = {"letterboxd_uri": uri, **movie}
            for field in ("directors", "countries", "main_actors"):
                row[field] = json.dumps(row[field], ensure_ascii=False)
            writer.writerow(row)
            file.flush()
            exported[uri] = movie
            show_progress()

        show_progress()
        try:
            while len(exported) < to_export:
                batch = build_movie_features(
                    ratings_path, api_key=api_key, doh=doh,
                    limit=min(BATCH_SIZE, to_export - len(exported)),
                    completed=completed, save_movie=save_movie,
                )
                if not batch:
                    break
                completed.update(batch)
        finally:
            print(file=sys.stderr)
    return exported


def main():
    parser = argparse.ArgumentParser(description="Build features for rated Letterboxd films.")
    parser.add_argument("--ratings", type=Path, default=RATINGS_PATH)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, help="Save rated films to a .csv or .json file.")
    parser.add_argument("--doh", action="store_true", help="Use curl with DNS over HTTPS.")
    args = parser.parse_args()
    if args.output is not None and args.output.suffix.lower() not in {".csv", ".json"}:
        parser.error("--output must end in .csv or .json")
    api_key = os.getenv("TMDB_API_KEY")
    if not api_key:
        parser.error("Set TMDB_API_KEY to your TMDB v3 API key.")
    try:
        if args.output is not None and args.output.suffix.lower() == ".csv":
            movies = export_movie_csv(
                args.output, args.ratings, api_key=api_key, limit=args.limit, doh=args.doh
            )
        else:
            movies = build_movie_features(
                args.ratings, api_key=api_key, limit=args.limit, doh=args.doh
            )
        if args.output is None:
            print(json.dumps(movies, ensure_ascii=False, indent=2))
        elif args.output.suffix.lower() == ".json":
            args.output.write_text(
                json.dumps(movies, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    except (RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    if args.output is not None:
        print(f"Saved {len(movies)} rated films to {args.output}")


if __name__ == "__main__":
    main()
