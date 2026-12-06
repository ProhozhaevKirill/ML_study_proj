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

        print(all_feature["description"])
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

    def KNN_MyOwn(self):

        distance_by_feature = {}

        # обучающая выборка
        for feature in ("duration_seconds", "tmdb_average_rating", "release_year"):
            values = self.x_train[feature]
            n_films = len(values)
            matrix_dist = np.full((n_films, n_films), np.nan)

            for i in range(n_films):
                for j in range(i, n_films):
                    dist = self.normalizationMAE(values[i], values[j], values)
                    matrix_dist[i,j] = dist
                    matrix_dist[j,i] = dist

            distance_by_feature[feature] = matrix_dist


        for feature in ("directors", "countries", "main_actors"):
            values = self.x_train[feature]
            n_films = len(values)
            matrix_dist = np.full((n_films, n_films), np.nan)

            for i in range(n_films-1):
                for j in range(i+1, n_films):
                    dist = self.get_Jakkar(values[i], values[j])
                    matrix_dist[i,j] = dist
                    matrix_dist[j,i] = dist

            distance_by_feature[feature] = matrix_dist


        values = self.x_train["description"]
        n_films = len(values)
        matrix_dist = np.full((n_films, n_films), np.nan)

        for i in range(n_films):
            for j in range(i, n_films):
                similarity = self.get_cos_sim(values[i], values[j])
                dist = (1 - similarity) / 2
                matrix_dist[i,j] = dist
                matrix_dist[j,i] = dist

            distance_by_feature["description"] = matrix_dist
        

        print(distance_by_feature)
        # print(all_pair_dist)
 
        # for i in range(len(self.x_train)):
        #     all_distance = np.array([])
        #     for j in range(len(self.x_train)):
        #         all_distance = np.append(all_distance, self.get_distance(self.x_train[i], self.x_train[j]))

        #     k_neibr = np.empty((len(all_distance), 2))
        #     for k in range(len(all_distance)):
        #         k_neibr[k, :1] = all_distance[k]
        #         k_neibr[k, 1] = y_train[k]

        #     k_neibr = k_neibr[k_neibr[:, 0].argsort()][1:self.neibr_count+1]

        #     count_1 = 0
        #     count_2 = 0
        #     count_3 = 0
        #     for z in range(len(k_neibr)):
        #         if k_neibr[z][-1] == 0:
        #             count_1 += 1
        #         elif k_neibr[z][-1] == 1:
        #             count_2 += 1
        #         else:
        #             count_3 += 1

        #     sol_for_1_point = max(count_1, count_2, count_3)
        #     if sol_for_1_point == count_1:
        #         all_pair.append([self.x_train[i], 0])
        #     elif sol_for_1_point == count_2:
        #         all_pair.append([self.x_train[i], 1])
        #     else:
        #         all_pair.append([self.x_train[i], 2])

        # # тестовая выборка
        # for i_test in range(len(x_test)):
        #     x_test_dist = np.array([])
        #     for j_train in range(len(self.x_train)):
        #         x_test_dist = np.append(x_test_dist, metrics_errorFunc.get_distance(x_test[i_test], self.x_train[j_train]))

        #     k_neibr_test = np.empty((len(x_test_dist), 2))
        #     for k_test in range(len(x_test_dist)):
        #         k_neibr_test[k_test, 0] = x_test_dist[k_test]
        #         k_neibr_test[k_test, 1] = y_train[k_test]

        #     k_neibr_test = k_neibr_test[k_neibr_test[:, 0].argsort()][0:self.neibr_count]

        #     count_1 = 0
        #     count_2 = 0
        #     count_3 = 0
        #     for z_test in range(len(k_neibr_test)):
        #         if k_neibr_test[z_test][-1] == 0:
        #             count_1 += 1
        #         elif k_neibr_test[z_test][-1] == 1:
        #             count_2 += 1
        #         elif k_neibr_test[z_test][-1] == 2:
        #             count_3 += 1
        #         else:
        #             print("kakiato zalupa 1")

        #     sol_for_1_point = max(count_1, count_2, count_3)
        #     if sol_for_1_point == count_1:
        #         prediction.append([x_test[i_test], y_test[i_test], 0])
        #     elif sol_for_1_point == count_2:
        #         prediction.append([x_test[i_test], y_test[i_test], 1])
        #     elif sol_for_1_point == count_3:
        #         prediction.append([x_test[i_test], y_test[i_test], 2])
        #     else:
        #         print("kakiato zalupa 2")


if __name__ == "__main__":
    path = Path(__file__).with_name("rated_movies.csv")

    model_ver1 = ModelManager(path)
    X, Y = model_ver1.get_array_from_pd_df()

    x_train, x_test, y_train, y_test = model_ver1.get_train(X, Y)

    # print(x_train)

    neibr = 3
    KNN_res = KNN(x_train, x_test, y_train, y_test, neibr)
    KNN_res.KNN_MyOwn()
