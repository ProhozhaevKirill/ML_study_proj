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

descr1 = "Мальчик-сирота Гарри Поттер узнаёт о своих магических способностях, поступает в школу волшебства Хогвартс, находит настоящих друзей и противостоит тёмному магу, стремящемуся завладеть философским камнем."
descr2 = "Одиннадцатилетний Гарри открывает для себя мир магии, знакомится с Роном и Гермионой, изучает волшебство и пытается помешать возвращению Волан-де-Морта, охотящегося за источником бессмертия."
obj = AttributeSamestMoviesDesription(descr1, descr2)
myOwn = obj.jakkar_metrics()
print(myOwn)
embedding = obj.embeddings()
print(embedding)
