import os
import math
import re
from collections import defaultdict, Counter
from typing import List, Dict, Set, Tuple


class SearchEngine:
    def __init__(self, data_dir: str, k: int = 3):
        """
        :param data_dir: путь к папке с текстовыми файлами
        :param k: размер k-грамм для wildcard поиска
        """
        self.data_dir = data_dir
        self.k = k

        # Основные структуры индексов
        self.inverted_index = defaultdict(set)  # type: Dict[str, Set[int]]
        self.positional_index = defaultdict(lambda: defaultdict(list))  # type: Dict[str, Dict[int, List[int]]]
        self.kgram_index = defaultdict(set)  # type: Dict[str, Set[str]]  # k-gram -> set(terms)

        # Для TF-IDF
        self.doc_term_freqs = {}  # type: Dict[int, Counter]
        self.doc_norms = {}  # type: Dict[int, float]
        self.N = 0  # type: int  # количество документов
        self.doc_ids = []  # type: List[int]  # список ID документов
        self.doc_id_to_path = {}  # type: Dict[int, str]

        # Регулярка для токенизации
        self.token_pattern = re.compile(r"\w+", re.UNICODE)

    # ---------- ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ ----------

    def _load_documents(self) -> List[Tuple[int, str]]:
        """
        Загружает документы из data_dir.
        Возвращает список кортежей (doc_id, text).
        """
        docs = []
        doc_id = 0
        for filename in sorted(os.listdir(self.data_dir)):
            path = os.path.join(self.data_dir, filename)
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            docs.append((doc_id, text))
            self.doc_ids.append(doc_id)
            self.doc_id_to_path[doc_id] = path
            doc_id += 1
        self.N = len(docs)
        return docs

    def _tokenize(self, text: str) -> List[str]:
        """
        Простая токенизация: берем последовательности \\w и приводим к lower.
        Тут же можно добавить стемминг/лемматизацию, если захочешь.
        """
        tokens = [m.group(0).lower() for m in self.token_pattern.finditer(text)]
        return tokens

    def _add_kgrams_for_term(self, term: str):
        """
        Строит k-граммы для терма и добавляет в k-gram индекс.
        Обычно добавляют границы: ^ и $ (например, ^info$, k=3 -> ^in, inf, nfo, fo$)
        """
        padded = "^{0}$".format(term)
        for i in range(len(padded) - self.k + 1):
            kgram = padded[i:i + self.k]
            self.kgram_index[kgram].add(term)

    # ---------- ПОСТРОЕНИЕ ИНДЕКСОВ ----------

    def build_indexes(self):
        """
        Основной метод: строит
        - инвертированный индекс
        - позиционный индекс
        - k-gram индекс
        - структуры для TF-IDF
        """
        docs = self._load_documents()
        for doc_id, text in docs:
            tokens = self._tokenize(text)

            # Для TF-IDF:
            term_freqs = Counter(tokens)
            self.doc_term_freqs[doc_id] = term_freqs

            # Инвертированный и позиционный индексы
            for position, term in enumerate(tokens):
                self.inverted_index[term].add(doc_id)
                self.positional_index[term][doc_id].append(position)

            # k-gram индекс строим по уникальным термам документа
            for term in term_freqs.keys():
                self._add_kgrams_for_term(term)

        # Предрасчет норм TF-IDF векторов документов
        self._compute_doc_norms()

    def _compute_doc_norms(self):
        """
        Предрасчитывает длины (нормы) TF-IDF векторов документов для косинусного ранжирования.
        Используем схему lnc для документов:
        - l: log(tf)
        - n: no idf
        - c: cosine normalization
        """
        for doc_id, term_freqs in self.doc_term_freqs.items():
            squared_sum = 0.0
            for term, tf in term_freqs.items():
                w_td = 1 + math.log10(tf) if tf > 0 else 0.0
                squared_sum += w_td * w_td
            self.doc_norms[doc_id] = math.sqrt(squared_sum) if squared_sum > 0 else 1.0

    # ---------- ЗДЕСЬ ПОТОМ СДЕЛАЕМ ПОИСК -----------

    # TODO: search_boolean()
    # TODO: search_phrase()
    # TODO: search_wildcard()
    # TODO: rank_jaccard()
    # TODO: rank_cosine()

def main():
    # Пример использования: построить индексы и ничего не падать :)
    data_dir = "data"
    engine = SearchEngine(data_dir=data_dir, k=3)
    print("Building indexes...")
    engine.build_indexes()
    print("Done. Loaded {} documents.".format(engine.N))

    # Позже сюда добавим демо-вызовы методов поиска и ранжирования.


if __name__ == "__main__":
    main()
