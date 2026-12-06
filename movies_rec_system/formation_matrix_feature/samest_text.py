import numpy as np
import pymorphy3
from sentence_transformers import SentenceTransformer, util

# Хуйня достает меру схожести описаний фильмов / режжесеров / актеров / cтран по метрик Жакара
class AttributeSamestMoviesDesription:
    def __init__(self, description1, description2):
        self.descr1 = description1
        self.descr2 = description2

    def lemmatization(self, a):
        morph = pymorphy3.MorphAnalyzer()
        all_lemm = np.array([])

        for lem in a:
            f_tag = morph.parse(lem)[0]
            all_lemm = np.append(all_lemm, f_tag.normal_form)
        return all_lemm

    def normalization_str(self, a):
        punctuation_marks = np.array(['.',',','!','?',';','"',"'"])
        a = a.lower().strip()

        for mark in punctuation_marks:
            a = a.replace(mark, ' ') 

        a = self.lemmatization(a)

        return a

    def jakkar_metrics(self):
        # a = self.normalization_str(self.descr1)
        # b = self.normalization_str(self.descr2)

        if len(set(self.descr1) | set(self.descr2)) == 0:
            return 0
        return len(set(self.descr1) & set(self.descr2)) / len(set(self.descr1) | set(self.descr2))

    def embeddings(self):

        model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        embeddings = model.encode([self.descr1, self.descr2])
        score = util.cos_sim(embeddings[0], embeddings[1]).item()

        return score

