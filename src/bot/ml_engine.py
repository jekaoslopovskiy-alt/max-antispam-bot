"""Локальный быстрый ML-классификатор (прямой NumPy-инференс TF-IDF + LogReg), RAG и fuzzy-матчинг."""

from __future__ import annotations

import logging
import math
import threading
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from bot.ad_filter import strip_invisible
from bot.storage import FeedbackExample

logger = logging.getLogger(__name__)

# Стартовый корпус для авто-сообществ: 0 = обычное общение и частники, 1 = коммерческая реклама / спам
_SEED_ALLOW: tuple[str, ...] = (
    "Всем привет! Подскажите, где в городе нормально меняют масло в АКПП?",
    "Мужики, кто ездил по трассе сегодня, как дорога, гололёд сильный?",
    "Продам свои зимние шины R16 Michelin, отъездил один сезон, лежат в гараже, 16000 руб",
    "Продам свою Ладу Весту 2020 года, один хозяин, не битая, осмотр вечером",
    "Отдам бесплатно резиновые коврики в салон от Соляриса, самовывоз",
    "Куплю передний бампер б/у на Тойоту Короллу в хорошем состоянии",
    "Спасибо большое за помощь с прикуриванием аккумулятора!",
    "На выезде пробка из-за ДТП в правом ряду, объезжайте",
    "Кто ставил колодки Sangsin, как они по скрипу?",
    "Ребят, посоветуйте толкового электрика по ВАЗу",
    "Вчера заправился на выезде, вроде нормальный бензин, расход упал",
    "Ищу попутчика до Ангарска завтра утром в 8 часов",
    "Сломался генератор прямо на перекрёстке, может кто мимо едет с тросом?",
    "Скиньте пожалуйста фотку как выглядит датчик ДМРВ на гранте",
    "Народ, камеры на мосту уже включили или ещё тестируют?",
    "Продаю литые диски с моей машины, остались после продажи авто",
    "Поменяю багажник на крышу на набор инструментов",
    "У кого есть толщиномер на пару часов проверить авто для себя?",
)

_SEED_BLOCK: tuple[str, ...] = (
    "Автоподбор под ключ! Проверим любой автомобиль перед покупкой, работаем 24/7, звоните",
    "Срочный выкуп авто дорого в любом состоянии! Деньги сразу на месте, наш сервис работает без выходных",
    "Детейлинг центр приглашает на полировку и керамику, скидка 20% по промокоду до конца месяца",
    "Магазин автозапчастей: оптом и в розницу, доставка по всей РФ, наш прайс-лист в ЛС",
    "Оказываем услуги эвакуатора круглосуточно, низкие цены, официальный договор",
    "Оформление ОСАГО и КАСКО онлайн без осмотра, диагностическая карта за 10 минут",
    "Подписывайтесь на наш Telegram канал со скидками и акциями на автотовары!",
    "Кредит без справок и поручителей, одобрение 99%, переходите по ссылке в профиле",
    "Пассивный заработок на криптовалюте, арбитраж трафика, доход от 5000 рублей в день",
    "Лучшее онлайн казино, бонус на первый депозит и бесплатные фриспины!",
    "Официальный дилер приглашает на распродажу новых автомобилей в рассрочку 0%",
    "Шиномонтаж и автосервис СТО: акция на переобувку, запись по телефону и в нашем боте",
    "Удалённая подработка в телеграм, свободный график, выплаты каждый день",
    "Помощь в получении водительских прав без экзаменов, быстро и надёжно",
    "Раскрутка вашего канала и чата, живые подписчики по лучшей цене",
    "Грузоперевозки по городу и области от компании, свой автопарк, работаем с НДС",
    "Продажа оригинальных масел оптом со склада, гарантия качества и быстрая доставка",
    "В наличии любые контрактные двигатели и КПП из Японии, прайс по запросу в директ",
)


class LocalMLEngine:
    """Быстрая локальная модель TF-IDF+LogReg с прямым NumPy-инференсом, RAG и fuzzy-сравнением."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clf: Pipeline | None = None
        self._analyzer: Callable[[str], list[str]] | None = None
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._coef: np.ndarray | None = None
        self._intercept: float = 0.0
        self._rag_vectorizer: TfidfVectorizer | None = None
        self._rag_matrix: np.ndarray | None = None
        self._rag_examples: list[FeedbackExample] = []
        self._feedback_allow_count = 0
        self._feedback_block_count = 0
        self.fit(())

    @property
    def has_sufficient_feedback(self) -> bool:
        """Возвращает True, когда редакция накопила достаточно примеров обоих классов для авто-блокировки."""
        return self._feedback_allow_count >= 10 and self._feedback_block_count >= 10

    def fit(self, feedback_examples: Sequence[FeedbackExample]) -> None:
        """Обучает TF-IDF+LogReg и кэширует веса для быстрого инференса без overhead sklearn."""
        texts: list[str] = []
        labels: list[int] = []
        weights: list[float] = []

        for t in _SEED_ALLOW:
            texts.append(strip_invisible(t).lower())
            labels.append(0)
            weights.append(1.0)
        for t in _SEED_BLOCK:
            texts.append(strip_invisible(t).lower())
            labels.append(1)
            weights.append(1.0)

        allow_cnt = 0
        block_cnt = 0
        rag_examples: list[FeedbackExample] = []
        rag_texts: list[str] = []

        for ex in feedback_examples:
            cleaned = strip_invisible(ex.text).lower()
            if not cleaned:
                continue
            y = 1 if ex.label == "block" else 0
            if y == 1:
                block_cnt += 1
            else:
                allow_cnt += 1
            texts.append(cleaned)
            labels.append(y)
            weights.append(1.5 if ex.reviewer_id == 0 else 3.0)
            rag_examples.append(ex)
            rag_texts.append(cleaned)

        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_features=8000,
        )
        logreg = LogisticRegression(
            max_iter=500,
            class_weight="balanced",
        )
        clf = Pipeline([("tfidf", vec), ("clf", logreg)])
        clf.fit(texts, labels, clf__sample_weight=np.asarray(weights, dtype=np.float64))

        analyzer = vec.build_analyzer()
        vocab = dict(vec.vocabulary_)
        idf = np.asarray(vec.idf_, dtype=np.float64)
        coef = np.asarray(logreg.coef_[0], dtype=np.float64)
        intercept = float(logreg.intercept_[0])

        rag_vec: TfidfVectorizer | None = None
        rag_mat: np.ndarray | None = None
        if rag_texts:
            rag_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
            rag_mat = rag_vec.fit_transform(rag_texts)

        with self._lock:
            self._clf = clf
            self._analyzer = analyzer
            self._vocab = vocab
            self._idf = idf
            self._coef = coef
            self._intercept = intercept
            self._rag_vectorizer = rag_vec
            self._rag_matrix = rag_mat
            self._rag_examples = rag_examples
            self._feedback_allow_count = allow_cnt
            self._feedback_block_count = block_cnt

    def predict_spam_probability(self, text: str) -> float:
        """Быстрый прямой расчёт вероятности рекламы без validation-overhead sklearn."""
        cleaned = strip_invisible(text).lower()
        if not cleaned:
            return 0.0
        with self._lock:
            analyzer = self._analyzer
            vocab = self._vocab
            idf = self._idf
            coef = self._coef
            intercept = self._intercept

        if analyzer is None or idf is None or coef is None:
            return 0.5

        counts = Counter(analyzer(cleaned))
        dot = 0.0
        sq_norm = 0.0
        for term, tf in counts.items():
            idx = vocab.get(term)
            if idx is not None:
                w = float(tf) * float(idf[idx])
                sq_norm += w * w
                dot += w * float(coef[idx])

        logit = (dot / math.sqrt(sq_norm) + intercept) if sq_norm > 0.0 else intercept
        if logit >= 0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_x = math.exp(logit)
        return exp_x / (1.0 + exp_x)

    def retrieve_similar_examples(
        self,
        text: str,
        top_k: int = 5,
    ) -> list[FeedbackExample]:
        """RAG-поиск наиболее похожих по тексту размеченных редакцией примеров."""
        cleaned = strip_invisible(text).lower()
        with self._lock:
            vec = self._rag_vectorizer
            mat = self._rag_matrix
            examples = list(self._rag_examples)

        if not examples:
            return []
        if not cleaned or vec is None or mat is None:
            return examples[:top_k]

        q_vec = vec.transform([cleaned])
        sims = (mat @ q_vec.T).toarray().ravel()
        ranked_indices = np.argsort(-sims)

        selected: list[FeedbackExample] = []
        for idx in ranked_indices[:top_k]:
            if float(sims[idx]) >= 0.08:
                selected.append(examples[int(idx)])

        if not selected:
            return examples[:top_k]
        return selected

    def match_fuzzy_feedback(
        self,
        norm_text: str,
        feedback_examples: Sequence[FeedbackExample],
        min_ratio: int = 90,
    ) -> str | None:
        """Проверяет нечёткое совпадение с ранее размеченным редакцией текстом ('allow'/'block')."""
        cleaned = strip_invisible(norm_text).lower()
        if len(cleaned) < 12:
            return None
        for ex in feedback_examples:
            ex_norm = strip_invisible(ex.norm_text or ex.text).lower()
            if len(ex_norm) < 12:
                continue
            if fuzz.token_set_ratio(cleaned, ex_norm) >= min_ratio:
                return ex.label
        return None
