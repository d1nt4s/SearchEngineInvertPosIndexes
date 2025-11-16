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

    def _phrase_in_doc(
        self,
        terms: List[str],
        postings_per_term: List[Dict[int, List[int]]],
        doc_id: int
    ) -> bool:
        """
        Проверяет, встречается ли фраза (последовательность terms)
        подряд в данном документе.
        Использует positional_index.
        """
        # Для каждого терма возьмём множество позиций в этом документе
        pos_sets: List[Set[int]] = []
        for postings in postings_per_term:
            positions = postings.get(doc_id, [])
            if not positions:
                return False
            pos_sets.append(set(positions))

        # Перебираем позиции первого терма и смотрим,
        # есть ли там цепочка p, p+1, p+2, ...
        first_positions = pos_sets[0]
        for p in first_positions:
            ok = True
            # i = 1..len(terms)-1, терм i должен стоять в позиции p+i
            for i in range(1, len(terms)):
                if (p + i) not in pos_sets[i]:
                    ok = False
                    break
            if ok:
                return True

        return False

    def _add_kgrams_for_term(self, term: str):
        """
        Строит k-граммы для терма и добавляет в k-gram индекс.
        Обычно добавляют границы: ^ и $ (например, ^info$, k=3 -> ^in, inf, nfo, fo$)
        """
        padded = "^{0}$".format(term)
        for i in range(len(padded) - self.k + 1):
            kgram = padded[i:i + self.k]
            self.kgram_index[kgram].add(term)

    def _kgrams_from_wildcard(self, pattern: str) -> List[str]:
        """
        Генерирует k-граммы из wildcard-паттерна.
        Пример:
           comp*  -> ^co, com, omp
           *tion  -> tio, ion, on$
           comp*ing -> ^co, com, omp, mpi, pin, ing
        k-граммы, содержащие *, пропускаются.
        """
        padded = f"^{pattern}$"
        kgrams = []
        for i in range(len(padded) - self.k + 1):
            kg = padded[i:i + self.k]
            if "*" in kg:
                continue
            kgrams.append(kg)
        return kgrams

    def _wildcard_candidates(self, pattern: str) -> Set[str]:
        """
        Возвращает набор термов-кандидатов по пересечению k-грамм.
        """
        kgrams = self._kgrams_from_wildcard(pattern)
        if not kgrams:
            # Если не получилось построить ни одной k-граммы
            # (например, патттерн слишком маленький),
            # то лучше вернуть ВСЕ термы.
            return set(self.inverted_index.keys())

        candidate_sets = []

        for kg in kgrams:
            candidate_sets.append(self.kgram_index.get(kg, set()))

        # пересекаем
        candidates = set(candidate_sets[0])
        for s in candidate_sets[1:]:
            candidates &= set(s)
            if not candidates:
                break

        return candidates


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

    # ---------- PHRASE POISK ----------

    def search_phrase(self, phrase: str) -> Set[int]:
        """
        Фразовый поиск по позиционному индексу.
        Примеры:
        - search_phrase('"information retrieval"')
        - search_phrase('information retrieval')

        Возвращает множество doc_id, где термины встречаются подряд.
        """
        phrase = phrase.strip()
        # Уберём внешние кавычки, если есть
        if phrase.startswith('"') and phrase.endswith('"') and len(phrase) >= 2:
            phrase = phrase[1:-1]

        terms = self._tokenize(phrase)
        if not terms:
            return set()

        # Фраза из одного слова – это обычный терм
        if len(terms) == 1:
            term = terms[0]
            return set(self.inverted_index.get(term, set()))

        # Собираем позиционные postings для каждого терма
        postings_per_term: List[Dict[int, List[int]]] = []
        for term in terms:
            postings = self.positional_index.get(term)
            if not postings:
                # если какого-то терма нет вообще, фразы нет нигде
                return set()
            postings_per_term.append(postings)

        # Документы, которые содержат все термы
        common_docs: Set[int] = set(postings_per_term[0].keys())
        for postings in postings_per_term[1:]:
            common_docs &= set(postings.keys())
            if not common_docs:
                return set()

        result: Set[int] = set()
        for doc_id in common_docs:
            if self._phrase_in_doc(terms, postings_per_term, doc_id):
                result.add(doc_id)

        return result

    def search_wildcard(self, pattern: str) -> Set[int]:
        """
        Wildcard поиск через k-gram индекс:
        поддерживает * в любом месте.
        Например:
            comp*
            *tion
            comp*ing
            c*mput*r
        """
        # Превращаем wildcard в regex: comp* -> ^comp.*$
        regex_pattern = "^" + pattern.replace("*", ".*") + "$"
        regex = re.compile(regex_pattern)

        # Кандидаты по k-grams
        candidates = self._wildcard_candidates(pattern)

        # Финальный отсев: только термы, реально подходящие regex'у
        matching_terms = [t for t in candidates if regex.match(t)]

        # Документы: объединение postings всех подходящих термов
        result_docs = set()
        for term in matching_terms:
            result_docs |= self.inverted_index.get(term, set())

        return result_docs

    # TODO: rank_jaccard()
    # TODO: rank_cosine()

def main():
    data_dir = "data"
    engine = SearchEngine(data_dir=data_dir, k=3)
    print("Building indexes...")
    engine.build_indexes()
    print(f"Done. Loaded {engine.N} documents.")

    # Пример: фразовый поиск
    # Wildcard search REPL
    while True:
        pattern = input("\nWildcard query (empty to exit): ").strip()
        if not pattern:
            break
        res = engine.search_wildcard(pattern)
        print(f"Found {len(res)} documents for wildcard [{pattern}]:")
        for doc_id in sorted(res):
            print(" ", doc_id, engine.doc_id_to_path[doc_id])


    # Тут можешь оставить/убрать REPL для Boolean-поиска,
    # который мы делали раньше.


    # Позже сюда добавим демо-вызовы методов поиска и ранжирования.


if __name__ == "__main__":
    main()
