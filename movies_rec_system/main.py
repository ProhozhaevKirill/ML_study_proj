import json
import numpy as np
from pathlib import Path

from formation_matrix_feature.feature import get_all_feature
from formation_matrix_feature.samest_text import AttributeSamestMoviesDesription
from sentence_transformers import SentenceTransformer, util

class ModelManager:
    def __init__(self, path):
        self.path = path

    def forming_XY_from_csv(self):
        feature = get_all_feature(self.path)
        data = feature.reader_csv()

        # print(data.info())

        X, Y = feature.get_X_Y(data)

        return X, Y

    def get_array_from_pd_df(self):
        X, Y = self.forming_XY_from_csv()

        model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        features = (
            "duration_seconds", "directors", "countries", "main_actors",
            "description", "tmdb_average_rating", "release_year",
        )
        list_features = {"directors", "countries", "main_actors"}

        all_feature = {}
        for feature in features:
            column = X[feature]

            if feature in list_features:
                column = column.fillna("[]").map(json.loads)

            if feature == "description":
                descriptions = column.fillna("").tolist()
                all_feature[feature] = model.encode(descriptions)

            else:
                all_feature[feature] = column.to_numpy()

        # print(all_feature["description"])
        return all_feature, np.array(Y * 2)

    def get_train(self, X, Y, proportion=0.8):
        idx = np.random.default_rng(42).permutation(len(Y))
        border = int(len(Y) * proportion)
        train_idx, test_idx = idx[:border], idx[border:]

        x_train = {name: values[train_idx] for name, values in X.items()}
        x_test = {name: values[test_idx] for name, values in X.items()}
        return x_train, x_test, Y[train_idx], Y[test_idx]
        


class metrics_errorFunc(AttributeSamestMoviesDesription):
    # рейтинг - нормированная удаленность от идеала
    def ten_dist(self, x1, x):
        mid_raiting = sum(x) / len(x)
        return (10 - x1) /  mid_raiting

    # длительность, год и рейтинг
    def normalizationMAE(self, t1, t2, t):
        return np.abs(t2 - t1) / (max(t) - min(t))
        
    # актеры, режисеры, страны
    def get_Jakkar(self, film1, film2):
        samest = AttributeSamestMoviesDesription(film1, film2)
        return samest.jakkar_metrics()
    
    # текстовое описание
    def get_cos_sim(self, film1, film2):
        score = util.cos_sim(film1, film2).item()
        return score
    
    # Анализ результатов - метрики качества
    def get_metrics_el(self, cl_pair, target_cl):
        all_el = {"TP": -1, "FP": -1, "TN": -1, "FN": -1}

        TP = FP = FN = TN = 0
        for pair in cl_pair:
            if pair[0] == target_cl:
                if pair[0] == pair[1]:
                    TP += 1
                else:
                    FP += 1
            else:
                if pair[0] == pair[1]:
                    TN += 1
                else:
                    FN += 1 
        
        all_el["TP"] = TP
        all_el["FP"] = FP
        all_el["TN"] = TN
        all_el["FN"] = FN

        return all_el

    def Accuracy(self, cl_pair, target_cl): 
        el = self.get_metrics_el(cl_pair, target_cl)
        return (el["TP"] + el["TN"]) / (el["TP"] + el["TN"] + el["FP"] + el["FN"])

    def Precission(self, cl_pair, target_cl):
        el = self.get_metrics_el(cl_pair, target_cl)
        return el["TP"] / (el["TP"] + el["FP"])

    def Recall(self, cl_pair, target_cl):
        el = self.get_metrics_el(cl_pair, target_cl)
        return el["TP"] / (el["TP"] + el["FN"])



class KNN(metrics_errorFunc):
    def __init__(self, x_train, x_test, y_train, y_test, neibr_count=5):
        self.x_train = x_train
        self.x_test = x_test
        self.y_train = y_train
        self.y_test = y_test

        self.neibr_count = neibr_count

    def KNN_MyOwn(self, feature_weights=None):
        distance_by_feature = {}

        # обучающая выборка
        for feature in ("duration_seconds", "tmdb_average_rating", "release_year"):
            values = self.x_train[feature]
            n_films = len(values)

            matrix_dist = np.zeros((n_films, n_films), dtype=float)
            for i in range(n_films):
                for j in range(i, n_films):
                    dist = self.normalizationMAE(values[i], values[j], values)
                    matrix_dist[i,j] = dist
                    matrix_dist[j,i] = dist

            distance_by_feature[feature] = matrix_dist


        for feature in ("directors", "countries", "main_actors"):
            values = self.x_train[feature]
            n_films = len(values)

            matrix_dist = np.zeros((n_films, n_films), dtype=float)

            for i in range(n_films-1):
                for j in range(i+1, n_films):
                    dist = 1 - self.get_Jakkar(values[i], values[j])
                    matrix_dist[i,j] = dist
                    matrix_dist[j,i] = dist

            distance_by_feature[feature] = matrix_dist

        values = self.x_train["description"]
        n_films = len(values)
        matrix_dist = np.zeros((n_films, n_films), dtype=float)

        for i in range(n_films):
            for j in range(i, n_films):
                similarity = self.get_cos_sim(values[i], values[j])
                dist = (1 - similarity) / 2
                matrix_dist[i,j] = dist
                matrix_dist[j,i] = dist

        distance_by_feature["description"] = matrix_dist

        feature_weights = {} if feature_weights is None else feature_weights
        unknown_features = feature_weights.keys() - distance_by_feature.keys()
        if unknown_features:
            raise ValueError(f"Unknown features: {', '.join(sorted(unknown_features))}")

        weights = np.array(
            [feature_weights.get(feature, 1.0) for feature in distance_by_feature],
            dtype=float,
        )
        if not np.all(np.isfinite(weights) & (weights >= 0)) or not np.any(weights > 0):
            raise ValueError("Feature weights must be finite and nonnegative, with at least one positive")

        matrices = np.stack(list(distance_by_feature.values()))
        valid = np.isfinite(matrices)
        weights = (weights / weights.max())[:, None, None]
        weighted_sum = (np.where(valid, matrices, 0.0) * weights).sum(axis=0)
        weight_sum = (valid * weights).sum(axis=0)
        self.combined_distances = np.divide(
            weighted_sum,
            weight_sum,
            out=np.full_like(weighted_sum, np.nan),
            where=weight_sum > 0,
        )

        self.neighbors = []
        self.predictions = []
        film_indices = np.arange(n_films)
        for i, distances in enumerate(self.combined_distances):
            candidates = film_indices[(film_indices != i) & np.isfinite(distances)]
            order = np.argsort(distances[candidates], kind="stable")
            indices = candidates[order[:self.neibr_count]]
            labels = self.y_train[indices]
            self.neighbors.append({
                "indices": indices,
                "distances": distances[indices],
                "labels": labels,
            })

            votes = {}
            for label in labels:
                votes[label] = votes.get(label, 0) + 1
            self.predictions.append(max(votes, key=votes.get, default=None))

        # print()
        
        return self.predictions



if __name__ == "__main__":
    path = Path(__file__).with_name("rated_movies.csv")

    model_ver1 = ModelManager(path)
    X, Y = model_ver1.get_array_from_pd_df()

    x_train, x_test, y_train, y_test = model_ver1.get_train(X, Y)
    
    best_count_neibr = 0
    count_neibr = 0 
    for k in range(1, 11):
        neibr = k
        KNN_res = KNN(x_train, x_test, y_train, y_test, neibr)
        pred = KNN_res.KNN_MyOwn()

        acc = np.array([0 for i in range(10)])
        for i in range(len(pred)):
            exact = np.abs(pred[i] - y_train[i])
            acc[int(exact)] += 1
        print("Для ", i, "соседей получаем:")
        print(acc)

        best_i = acc[0]
        
        if best_i >= best_count_neibr:
            best_count_neibr = best_i
            count_neibr = k

        print("'Лучшее по точным совпадениям' кол-во соседей: ", count_neibr)

