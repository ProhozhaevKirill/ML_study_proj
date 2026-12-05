from formation_matrix_feature.feature import get_all_feature
from formation_matrix_feature.samest_text import AttributeSamestMoviesDesription

import numpy as np
from pathlib import Path

class ModelManager:
    def __init__(self, path):
        self.path = path

    def forming_XY_from_csv(self):
        feature = get_all_feature(self.path)
        data = feature.reader_csv()

        X, Y = feature.get_X_Y(data)

        return X, Y

    def get_train(self, X, Y, proportion=0.8):
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(X))
        # X, Y = X[idx], Y[idx]
        border = int(len(X) * proportion)

        return X.iloc[:border], X.iloc[border:], Y.iloc[:border], Y.iloc[border:]


class metrics_errorFunc:
    def __init__(self, neibr):
        self.neibr = neibr

    def get_distance(self, x1, x2):
        sq_sum = 0
        for i in range(len(x1)):
            sq_sum += (x1[i] - x2[i]) ** 2
        return np.sqrt(sq_sum)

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



class KNN_MyOwn(ModelManager, metrics_errorFunc):
    def __init__(self, X, Y, neibr_count=5):
        self.X = X
        self.Y = Y
        self.neibr_count = neibr_count

    def KNN(self):

        all_pair = []
        prediction = []

        # обучающая выборка
        for i in range(len(x_train)):
            all_distance = np.array([])
            for j in range(len(x_train)):
                all_distance = np.append(all_distance, self.get_distance(x_train[i], x_train[j]))

            k_neibr = np.empty((len(all_distance), 2))
            for k in range(len(all_distance)):
                k_neibr[k, :1] = all_distance[k]
                k_neibr[k, 1] = y_train[k]

            k_neibr = k_neibr[k_neibr[:, 0].argsort()][1:self.neibr_count+1]

            count_1 = 0
            count_2 = 0
            count_3 = 0
            for z in range(len(k_neibr)):
                if k_neibr[z][-1] == 0:
                    count_1 += 1
                elif k_neibr[z][-1] == 1:
                    count_2 += 1
                else:
                    count_3 += 1

            sol_for_1_point = max(count_1, count_2, count_3)
            if sol_for_1_point == count_1:
                all_pair.append([x_train[i], 0])
            elif sol_for_1_point == count_2:
                all_pair.append([x_train[i], 1])
            else:
                all_pair.append([x_train[i], 2])

        # тестовая выборка
        for i_test in range(len(x_test)):
            x_test_dist = np.array([])
            for j_train in range(len(x_train)):
                x_test_dist = np.append(x_test_dist, metrics_errorFunc.get_distance(x_test[i_test], x_train[j_train]))

            k_neibr_test = np.empty((len(x_test_dist), 2))
            for k_test in range(len(x_test_dist)):
                k_neibr_test[k_test, 0] = x_test_dist[k_test]
                k_neibr_test[k_test, 1] = y_train[k_test]

            k_neibr_test = k_neibr_test[k_neibr_test[:, 0].argsort()][0:self.neibr_count]

            count_1 = 0
            count_2 = 0
            count_3 = 0
            for z_test in range(len(k_neibr_test)):
                if k_neibr_test[z_test][-1] == 0:
                    count_1 += 1
                elif k_neibr_test[z_test][-1] == 1:
                    count_2 += 1
                elif k_neibr_test[z_test][-1] == 2:
                    count_3 += 1
                else:
                    print("kakiato zalupa 1")

            sol_for_1_point = max(count_1, count_2, count_3)
            if sol_for_1_point == count_1:
                prediction.append([x_test[i_test], y_test[i_test], 0])
            elif sol_for_1_point == count_2:
                prediction.append([x_test[i_test], y_test[i_test], 1])
            elif sol_for_1_point == count_3:
                prediction.append([x_test[i_test], y_test[i_test], 2])
            else:
                print("kakiato zalupa 2")


if __name__ == "__main__":
    path = Path(__file__).with_name("rated_movies.csv")

    model_ver1 = ModelManager(path)

    X, Y = model_ver1.forming_XY_from_csv()
    x_train, x_test, y_train, y_test = model_ver1.get_train(X, Y)

    print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)
