import numpy as np
import pymorphy3
from sentence_transformers import SentenceTransformer, util

# Хуйня достает меру схожести описаний фильмов с помощью эмбеддингов и метрики Жакара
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

    def embeddings(self):

        model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        embeddings = model.encode([self.descr1, self.descr2])
        score = util.cos_sim(embeddings[0], embeddings[1]).item()

        return score


    def normalization_str(self, a):
        punctuation_marks = np.array(['.',',','!','?',';','"',"'"])
        a = a.lower().strip()

        for mark in punctuation_marks:
            a = a.replace(mark, ' ') 

        a = a.split()
        a = self.lemmatization(a)

        return set(a)

    def jakkar_metrics(self):
        a = self.normalization_str(self.descr1)
        b = self.normalization_str(self.descr2)

        # print(a)
        # print(b)
        if len(a | b) == 0:
            return 0
        return len(a & b) / len(a | b)

# descr1 = "A young orphan discovers his magical abilities, attends Hogwarts School of Witchcraft and Wizardry, makes new friends, and confronts a dark wizard seeking immortality."
# descr2 = "An abandoned boy enters a secret world of sorcery, studies supernatural arts at a mysterious academy, forms close friendships, and battles an evil force pursuing eternal life."
# obj = AttributeSamestMoviesDesription(descr1, descr2)
# myOwn = obj.jakkar_metrics()
# print(myOwn)
# embedding = obj.embeddings()
# print(embedding)
