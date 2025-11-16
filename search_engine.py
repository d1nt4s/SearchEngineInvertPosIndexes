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

    def _candidate_docs(self, terms: List[str]) -> Set[int]:
        """
        Возвращает множество документов, в которых есть хотя бы один из термов.
        Используем для ранжирования, чтобы не считать нули для всех остальных.
        """
        candidates: Set[int] = set()
        for term in terms:
            candidates |= self.inverted_index.get(term, set())
        return candidates

    def _idf(self, term: str) -> float:
        """
        IDF для схемы ltc (только для запроса).
        idf = log10(N / df)
        """
        df = len(self.inverted_index.get(term, []))
        if df == 0:
            return 0.0
        return math.log10(self.N / df)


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

    def rank_jaccard(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Ранжирование по Jaccard коэффициенту.
        Возвращает список (doc_id, score), отсортированный по убыванию score.
        """
        terms = self._tokenize(query)
        if not terms:
            return []

        query_set = set(terms)

        # Берем только документы, в которых есть хотя бы один терм
        candidate_docs = self._candidate_docs(terms)
        scores: List[Tuple[int, float]] = []

        for doc_id in candidate_docs:
            doc_terms = set(self.doc_term_freqs[doc_id].keys())
            intersection = len(query_set & doc_terms)
            union = len(query_set | doc_terms)
            if union == 0:
                continue
            score = intersection / union
            if score > 0:
                scores.append((doc_id, score))

        # сортируем по убыванию score, при равенстве – по doc_id
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]

    def rank_cosine(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Ранжирование по TF-IDF (lnc.ltc) + косинусная схожесть.
        Возвращает список (doc_id, score), отсортированный по убыванию score.
        """
        terms = self._tokenize(query)
        if not terms:
            return []

        # tf_q
        tf_q = Counter(terms)

        # веса запроса (ltc): w_tq = (1 + log10(tf_q)) * idf
        query_weights: Dict[str, float] = {}
        for term, tf in tf_q.items():
            if tf <= 0:
                continue
            w_tq = (1 + math.log10(tf)) * self._idf(term)
            if w_tq > 0:
                query_weights[term] = w_tq

        if not query_weights:
            return []

        # нормировка запроса (c)
        sq_sum = sum(w * w for w in query_weights.values())
        norm_q = math.sqrt(sq_sum) if sq_sum > 0 else 1.0
        for term in list(query_weights.keys()):
            query_weights[term] /= norm_q

        # кандидаты – документы, содержащие хотя бы один терм запроса
        candidate_docs = self._candidate_docs(list(query_weights.keys()))
        scores: List[Tuple[int, float]] = []

        for doc_id in candidate_docs:
            doc_tf = self.doc_term_freqs[doc_id]
            norm_d = self.doc_norms.get(doc_id, 1.0)
            if norm_d == 0:
                continue

            # скалярное произведение: sum_t w_tq * w_td
            dot = 0.0
            for term, w_tq in query_weights.items():
                tf_d = doc_tf.get(term, 0)
                if tf_d == 0:
                    continue
                w_td = 1 + math.log10(tf_d)  # lnc: только log(tf), без idf, нормировка уже в norm_d
                dot += w_tq * w_td

            if dot == 0.0:
                continue

            score = dot / norm_d
            scores.append((doc_id, score))

        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]

    def print_inverted_index(self, max_terms: int = None):
        """
        Выводит инвертированный индекс в читаемом формате.
        :param max_terms: максимальное количество терминов для вывода (None = все)
        """
        terms = sorted(self.inverted_index.keys())
        
        if max_terms is not None and max_terms > 0:
            terms = terms[:max_terms]
        
        print(f"\nInverted Index ({len(terms)} terms):")
        print("-" * 60)
        
        for term in terms:
            doc_ids = sorted(self.inverted_index[term])
            print(f"{term:20s} -> {doc_ids}")


def main():
    data_dir = "data"
    engine = SearchEngine(data_dir=data_dir, k=3)
    print("Building indexes...")
    engine.build_indexes()
    print(f"Done. Loaded {engine.N} documents.")

    while True:
        print("\n=== MENU ===")
        print("1) Boolean search")
        print("2) Phrase search")
        print("3) Wildcard search")
        print("4) Print inverted index (first N terms)")
        print("5) Ranking (Jaccard + Cosine)")
        print("0) Exit")
        choice = input("Choice: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            q = input("Boolean query: ").strip()
            res = engine.search_boolean(q)
            print(f"Found {len(res)} documents:")
            for doc_id in sorted(res):
                print(" ", doc_id, engine.doc_id_to_path[doc_id])

        elif choice == "2":
            q = input("Phrase query (with or without quotes): ").strip()
            res = engine.search_phrase(q)
            print(f"Found {len(res)} documents:")
            for doc_id in sorted(res):
                print(" ", doc_id, engine.doc_id_to_path[doc_id])

        elif choice == "3":
            q = input("Wildcard pattern (* allowed): ").strip()
            res = engine.search_wildcard(q)
            print(f"Found {len(res)} documents:")
            for doc_id in sorted(res):
                print(" ", doc_id, engine.doc_id_to_path[doc_id])

        elif choice == "4":
            n_str = input("How many terms to print (empty = all): ").strip()
            n = int(n_str) if n_str else None
            engine.print_inverted_index(max_terms=n)

        elif choice == "5":
            q = input("Ranking query: ").strip()

            print("\nTop 10 by Jaccard:")
            jaccard_results = engine.rank_jaccard(q, top_k=10)
            for doc_id, score in jaccard_results:
                path = engine.doc_id_to_path.get(doc_id, f"id={doc_id}")
                print(f"  {doc_id:3d}  score={score:.4f}  {path}")

            print("\nTop 10 by cosine (TF-IDF lnc.ltc):")
            cosine_results = engine.rank_cosine(q, top_k=10)
            for doc_id, score in cosine_results:
                path = engine.doc_id_to_path.get(doc_id, f"id={doc_id}")
                print(f"  {doc_id:3d}  score={score:.4f}  {path}")

        else:
            print("Unknown choice.")



if __name__ == "__main__":
    main()
