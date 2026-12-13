import sys


def main():
    if sys.argv[1:] == ["--knn"]:
        from knn import run_knn
        run_knn()
    else:
        from recommend import main as run_recommender
        run_recommender()


if __name__ == "__main__":
    main()
