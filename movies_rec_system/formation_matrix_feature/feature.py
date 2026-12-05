import pandas as pd

class get_all_feature:
    def __init__(self, path):
        self.path = path

    # Достаем данные из csv
    def reader_csv(self):
        df = pd.read_csv(self.path, encoding="utf-8-sig")
        return df
    
    # Удаление фильмов, если отсутствует рейтинг фильма (исправить потом с помощью API letterbox)
    def drop_empty_movies(self, data):
        return data.dropna(subset=["tmdb_average_rating"])

    # Разбиение данных на матрицу признаков и метку класса
    def get_X_Y(self, data):
        data = self.drop_empty_movies(data)

        X = data.copy()
        Y = X.pop("letterboxd_user_rating")

        return X, Y