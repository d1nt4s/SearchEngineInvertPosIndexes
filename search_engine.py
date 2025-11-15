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
        self.inverted_index: Dict[str, Set[int]] = defaultdict(set)
        self.positional_index: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.kgram_index: Dict[str, Set[str]] = defaultdict(set)  # k-gram -> set(terms)

        # Для TF-IDF
        self.doc_term_freqs: Dict[int, Counter] = {}
        self.doc_norms: Dict[int, float] = {}
        self.N: int = 0  # количество документов
        self.doc_ids: List[int] = []  # список ID документов
        self.doc_id_to_path: Dict[int, str] = {}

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

    def _to_rpn(self, tokens: List[str]) -> List[str]:
        """
        Переводит список токенов в постфиксную запись (Reverse Polish Notation)
        с учётом приоритета операторов:
        NOT (3) > AND (2) > OR (1)
        """
        output: List[str] = []
        stack: List[str] = []

        precedence = {
            "NOT": 3,
            "AND": 2,
            "OR": 1,
        }

        for token in tokens:
            if token in ("AND", "OR", "NOT"):
                # для NOT делаем его правой ассоциативностью (обрабатываем только NOT над NOT)
                if token == "NOT":
                    while stack and stack[-1] == "NOT":
                        output.append(stack.pop())
                else:
                    # AND и OR – лево-ассоциативные
                    while stack and stack[-1] in precedence and precedence[stack[-1]] >= precedence[token]:
                        output.append(stack.pop())
                stack.append(token)

            elif token == "(":
                stack.append(token)

            elif token == ")":
                # выталкиваем до открывающей скобки
                while stack and stack[-1] != "(":
                    output.append(stack.pop())
                if stack and stack[-1] == "(":
                    stack.pop()  # убрать "("

            else:
                # это терм
                output.append(token)

        # остаток стека
        while stack:
            output.append(stack.pop())

        return output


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

    # ---------- BOOLEAN POISK ----------

    def _tokenize_boolean_query(self, query: str) -> List[str]:
        """
        Разбирает Boolean-запрос в токены:
        - слова (термы)
        - операторы AND/OR/NOT
        - скобки ( и )
        Пример: 'apple AND (banana OR NOT orange)'
        -> ['apple', 'AND', '(', 'banana', 'OR', 'NOT', 'orange', ')']
        """
        pattern = re.compile(r"\w+|\(|\)")
        raw_tokens = pattern.findall(query)
        tokens: List[str] = []

        for t in raw_tokens:
            if t == "(" or t == ")":
                tokens.append(t)
            else:
                up = t.upper()
                if up in ("AND", "OR", "NOT"):
                    tokens.append(up)          # оператор храним в верхнем регистре
                else:
                    tokens.append(t.lower())   # термы приводим к lower, как в индексе

        return tokens

    def search_boolean(self, query: str) -> Set[int]:
        """
        Выполняет Boolean-поиск по запросу с AND/OR/NOT и скобками.
        Возвращает множество doc_id.
        """
        tokens = self._tokenize_boolean_query(query)
        if not tokens:
            return set()

        rpn = self._to_rpn(tokens)
        all_docs: Set[int] = set(self.doc_ids)
        stack: List[Set[int]] = []

        for token in rpn:
            if token in ("AND", "OR", "NOT"):
                if token == "NOT":
                    if not stack:
                        # Формально "NOT" без операнда – некорректный запрос.
                        # Можно вернуть пустое множество или ALL_DOCS.
                        # Оставим безопасный вариант – пустой результат.
                        return set()
                    operand = stack.pop()
                    stack.append(all_docs - operand)
                else:
                    # AND / OR – бинарные операторы
                    if len(stack) < 2:
                        return set()
                    right = stack.pop()
                    left = stack.pop()
                    if token == "AND":
                        stack.append(left & right)
                    else:  # OR
                        stack.append(left | right)
            else:
                # это терм
                postings = self.inverted_index.get(token, set())
                stack.append(set(postings))

        if not stack:
            return set()

        result = stack.pop()
        # На всякий случай, если в стеке осталось что-то ещё, игнорируем.
        return result


    # TODO: search_phrase()
    # TODO: search_wildcard()
    # TODO: rank_jaccard()
    # TODO: rank_cosine()

def main():
    data_dir = "data"
    engine = SearchEngine(data_dir=data_dir, k=3)
    print("Building indexes...")
    engine.build_indexes()
    print(f"Done. Loaded {engine.N} documents.")

    # Небольшой REPL для Boolean-поиска
    while True:
        query = input("\nBoolean query (empty to exit): ").strip()
        if not query:
            break
        result = engine.search_boolean(query)
        print(f"Found {len(result)} documents:")
        for doc_id in sorted(result):
            path = engine.doc_id_to_path.get(doc_id, f"id={doc_id}")
            print(f"  {doc_id}: {path}")

    # Позже сюда добавим демо-вызовы методов поиска и ранжирования.


if __name__ == "__main__":
    main()
