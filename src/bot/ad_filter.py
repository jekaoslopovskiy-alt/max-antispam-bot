"""Детектор рекламы, спама, инвайт-ссылок, анти-обхода и триггерный префильтр для LLM."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlparse

import numpy as np

from bot.config import ChatPolicy

# Невидимые символы, которыми спамеры разбивают слова для обхода фильтров
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\xad]+")
_WHITESPACE_RE = re.compile(r"\s+")
# Быстрая проверка в C: есть ли нестандартный Unicode (Zalgo, обведённые буквы, мат. шрифты, zero-width)
_NEEDS_UNICODE_CLEAN_RE = re.compile(
    r"[^\x20-\x7eа-яА-ЯёЁ\s\n\t.,!?:;\"'()\[\]\-+=/@#№₽%$€*&]"
)

# Обведённые/квадратные буквы Unicode (ⓐ-ⓩ, Ⓐ-Ⓩ, 🅐-🅩, 🅰-🆉)
_CIRCLED_MAP: dict[int, str] = {}
for _i in range(26):
    _CIRCLED_MAP[ord("ⓐ") + _i] = chr(ord("a") + _i)
    _CIRCLED_MAP[ord("Ⓐ") + _i] = chr(ord("a") + _i)
    _CIRCLED_MAP[0x1F150 + _i] = chr(ord("a") + _i)
    _CIRCLED_MAP[0x1F170 + _i] = chr(ord("a") + _i)

# Таблица подмены латиницы на кириллицу (homoglyph folding)
_LATIN_TO_CYRILLIC = str.maketrans(
    {
        "a": "а",
        "b": "в",
        "c": "с",
        "e": "е",
        "h": "н",
        "k": "к",
        "m": "м",
        "o": "о",
        "p": "р",
        "t": "т",
        "x": "х",
        "y": "у",
        "3": "з",
        "0": "о",
    }
)

# Транслит (kazino -> казино, kripta -> крипта, avtopodbor -> автоподбор)
_TRANSLIT_MULTI: tuple[tuple[str, str], ...] = (
    ("shch", "щ"),
    ("sch", "щ"),
    ("yo", "ё"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ts", "ц"),
    ("ch", "ч"),
    ("sh", "ш"),
    ("yu", "ю"),
    ("ya", "я"),
)
_TRANSLIT_SINGLE = str.maketrans(
    {
        "a": "а",
        "b": "б",
        "v": "в",
        "g": "г",
        "d": "д",
        "e": "е",
        "z": "з",
        "i": "и",
        "j": "й",
        "k": "к",
        "l": "л",
        "m": "м",
        "n": "н",
        "o": "о",
        "p": "п",
        "r": "р",
        "s": "с",
        "t": "т",
        "u": "у",
        "f": "ф",
        "c": "к",
        "y": "ы",
        "w": "в",
        "x": "кс",
        "h": "х",
    }
)

# Словарь числительных для отлова телефонов прописью ("восемь девятьсот девяносто девять...")
_SPOKEN_UNITS: dict[str, int] = {
    "ноль": 0,
    "нуль": 0,
    "один": 1,
    "одна": 1,
    "единица": 1,
    "два": 2,
    "две": 2,
    "двойка": 2,
    "три": 3,
    "тройка": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
}
_SPOKEN_TEENS: dict[str, int] = {
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
}
_SPOKEN_TENS: dict[str, int] = {
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
}
_SPOKEN_HUNDREDS: dict[str, int] = {
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
}

# URL и домены (включая сокращатели и инвайты в мессенджеры)
_URL_RE = re.compile(
    r"(?i)(?:https?://|tg://|max://)?(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:ru|su|рф|com|net|org|info|biz|me|io|pro|shop|store|online|site|xyz|top|club|link|click|cc|ly|to|gl|tv|kz|by|ua)"
    r"(?:/[^\s<>\"'\)\]]*)?"
)
_MESSENGER_INVITE_RE = re.compile(
    r"(?i)(?:t\.me|telegram\.me|max\.ru|vk\.com|vk\.cc|wa\.me|chat\.whatsapp\.com|clck\.ru|bit\.ly|tinyurl\.com|goo\.su|qps\.ru|vk\.me|ya\.cc|cutt\.ly)/[^\s<>\"'\)\]]+"
)
_MENTION_SPAM_RE = re.compile(r"(?<!\S)@[a-zA-Z0-9_]{4,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8|7)[\s\-\(\)]*\d{3}[\s\-\(\)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)")
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]{2,}")
_MIXED_WORD_RE = re.compile(r"(?u)\b(?=[a-zа-яё]*[а-яё])(?=[a-zа-яё]*[a-z])[a-zа-яё]{4,}\b", re.IGNORECASE)

# Запрещённые сторонние каналы-конкуренты (блокируются всегда, в т.ч. в новостях и подписях)
_COMPETITOR_CHANNEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\w)[дd][тt][пp][\s_\-./]*38(?!\d)", re.IGNORECASE),
    re.compile(r"(?<!\w)дтп[\s_\-./]*тридцать[\s_\-]*восемь(?!\w)", re.IGNORECASE),
)

# Жёсткие стоп-фразы, которые всегда являются нежелательным спамом
DEFAULT_HARD_AD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:казино|casino|1win|melbet|1xbet|pin[\s\-]?up|mostbet|vulkan\s*(?:vegas|casino|royal|24|club|bet)|казино\s+вулкан|вулкан\s+(?:казино|вегас|рояль|удачи|24|клуб|ставки|слоты|онлайн|делюкс|платинум)|слоты|фриспин)\b"),
    re.compile(r"\b(?:ставки\s+на\s+спорт|договорн(?:ые|ой)\s+матч|прогнозы\s+на\s+спорт)\b"),
    re.compile(r"\b(?:крипт[аоы]|арбитраж\s+трафика|p2p[\s\-]?связк|пассивн(?:ый|ого)\s+доход|сигнал[ыа]\s+на\s+фьючерс)\b"),
    re.compile(r"\b(?:заработок\s+(?:от|в)\s+\d+|доход\s+от\s+\d+|удаленн(?:ая|ой)\s+работ[аеы]\s+от\s+\d+|подработка\s+в\s+телеграм)\b"),
    re.compile(r"\b(?:права\s+без\s+экзамен|водительское\s+удостоверение\s+без|купить\s+права|справка\s+гибдд\s+без)\b"),
    re.compile(r"\b(?:осаго\s+без\s+осмотра|диагностическая\s+карта\s+онлайн|техосмотр\s+без\s+заезда)\b"),
    re.compile(r"\b(?:пробив\s+по\s+баз|детализация\s+звонков|взлом\s+аккаунт)\b"),
    re.compile(r"\b(?:интим\s+услуг|эскорт|закладк[иа]\s+(?:в\s+городе|опт|клад|магнит|тайник|работа|курьер|тг|телеграм)|кладмен|закладчик\w*|мефедрон|шишки\s+опт|бот\s+автопродаж)\b"),
    re.compile(r"\b(?:раскрутка\s+(?:счета|канала|группы)|накрутка\s+подписчиков)\b"),
)

# Явно коммерческие маркеры (не срабатывают на частников "продам свои шины")
_COMMERCIAL_SIGNALS: tuple[tuple[re.Pattern[str], int, str], ...] = (
    (re.compile(r"\b(?:оказываем\s+услуги|наши\s+услуги|автоподбор\s+под\s+ключ|срочный\s+выкуп|выкуп\s+авто\s+дорого|эвакуатор\s+(?:круглосуточно|24/7)|ремонт\s+под\s+ключ|кредит\s+без\s+справок|займ\s+онлайн|детейлинг\s+центр|автосалон|официальный\s+дилер)\b"), 3, "коммерческий сервис"),
    (re.compile(r"\b(?:оптом|в\s+рассрочку|работаем\s+24/7|работаем\s+без\s+выходных|наш\s+прайс|прайс[\s\-]?лист|акция\s+до|скидка\s+по\s+промокоду|промокод|гарантия\s+от\s+сервиса|доставка\s+по\s+всей\s+рф)\b"), 2, "коммерческий шаблон"),
    (re.compile(r"\b(?:подписывай(?:ся|тесь)\s+на\s+(?:канал|чат)|переходи(?:те)?\s+по\s+ссылке|ссылка\s+в\s+(?:профиле|описании|био)|ник\s+в\s+(?:профиле|описании)|пиши(?:те)?\s+в\s+телегу|тг\s+в\s+(?:профиле|описании)|подробнее\s+в\s+нашем\s+(?:тг|канале|боте))\b"), 2, "промо-призыв"),
    (re.compile(r"(?:🔥|💥|💰|💸|🚨|✅|👇|👉|📲|💎){3,}"), 1, "рекламные эмодзи"),
)

# Дополнительные сигналы (учитываются правилами только если allow_private_ads=False)
_PRIVATE_OR_MIXED_SIGNALS: tuple[tuple[re.Pattern[str], int, str], ...] = (
    (re.compile(r"\b(?:продам|продаю|продажа|распродажа|в\s+наличии)\b"), 2, "продажа"),
    (re.compile(r"\b(?:пиши(?:те)?\s+в\s+(?:лс|личку|директ|тг|telegram|ватсап|whatsapp))\b"), 1, "контакт в ЛС"),
    (re.compile(r"(?:\d[\d\s]{1,9}\s*(?:₽|руб\.?|р\.|usdt|\$|€))"), 1, "цена/валюта"),
)

# Триггерные слова для умного вызова LLM (smart-режим)
_LLM_TRIGGER_RE = re.compile(
    r"(?:продам|продаю|продажа|услуг|сервис|ремонт|выкуп|подбор|эвакуатор|мойк|детейлинг|шиномонтаж|"
    r"запчаст|резин|шин[аы]|диск[иа]|акци|скидк|промокод|прайс|оптом|в\s+наличии|под\s+ключ|"
    r"кредит|займ|осаго|каско|страхов|доставк|гарант|канал|групп|бот|подпис|заказ|"
    r"пиши|звони|тел\.|контакт|профил|описани|био|подробнее|₽|руб|usdt|24/7)"
)

MARKETPLACE_DOMAINS: tuple[str, ...] = (
    "ozon.ru",
    "ozon.by",
    "ozon.kz",
    "wildberries.ru",
    "wb.ru",
)

_MARKETPLACE_SELLER_HOSTS: frozenset[str] = frozenset(
    {
        "seller.ozon.ru",
        "seller.wildberries.ru",
        "seller.wb.ru",
    }
)

_MARKETPLACE_SELF_PROMO_RE = re.compile(
    r"(?:\b(?:наш|мой|свой)\s+(?:магазин|бренд|товар|артикул)|"
    r"\b(?:наши|мои|свои)\s+товар[аыов]*|"
    r"\b(?:наша|моя|своя)\s+карточк[ауеи]|"
    r"\bсобственн(?:ое|ого)\s+производств|"
    r"\bнаш(?:е|его)\s+производств|"
    r"\bот\s+производителя\b|\bпрямо\s+с\s+фабрики\b|"
    r"\b(?:заказывайте|покупайте|берите)\s+у\s+нас\b|"
    r"\bу\s+нас\s+на\s+(?:озон[ае]?|ozon|вб|wb|вайлдберри[зс])\b|"
    r"\bв\s+нашем\s+(?:магазине|каталоге|ассортименте)\b|"
    r"\b(?:новая\s+партия|свежее\s+поступление|открыли\s+магазин)\b|"
    r"\bскидка\s+для\s+(?:участников|подписчиков)\s+(?:чата|группы|канала))"
)

_STRICTNESS_THRESHOLDS = {
    "low": 5,
    "medium": 3,
    "high": 2,
}


@dataclass(slots=True)
class MessageSnapshot:
    """Нормализованный снимок входящего или отредактированного сообщения."""

    chat_id: int
    user_id: int
    message_id: str
    text: str = ""
    markup_urls: tuple[str, ...] = ()
    attachment_texts: tuple[str, ...] = ()
    attachment_types: tuple[str, ...] = ()
    image_urls: tuple[str, ...] = ()
    is_forward: bool = False
    forward_from_bot_or_channel: bool = False
    reply_to_text: str = ""
    reply_to_other_user: bool = False
    timestamp: float = 0.0


@dataclass(slots=True)
class ModerationDecision:
    """Результат проверки сообщения."""

    is_violation: bool
    category: str = ""  # "ad" | "flood" | ""
    reason: str = ""
    matched_rule: str = ""
    score: int = 0


@lru_cache(maxsize=2048)
def _clean_exotic_text(text: str) -> str:
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = cleaned.translate(_CIRCLED_MAP)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Mn")
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Mn")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def strip_invisible(text: str) -> str:
    """Быстрая очистка: fast-path для обычного текста и полная NFKC/Mn-очистка для экзотического Unicode."""
    if not text:
        return ""
    if not _NEEDS_UNICODE_CLEAN_RE.search(text):
        return _WHITESPACE_RE.sub(" ", text).strip()
    return _clean_exotic_text(text)


def fold_homoglyphs(text: str) -> str:
    """Приводит текст к нижнему регистру и заменяет латинские двойники на кириллицу."""
    return strip_invisible(text).lower().translate(_LATIN_TO_CYRILLIC)


def translit_to_cyrillic(text: str) -> str:
    """Переводит латинский транслит в кириллицу для отлова слов вроде 'kazino', 'avtopodbor'."""
    lower = strip_invisible(text).lower()
    for src, dst in _TRANSLIT_MULTI:
        lower = lower.replace(src, dst)
    return lower.translate(_TRANSLIT_SINGLE)


def has_mixed_script_evasion(text: str) -> bool:
    """Обнаруживает слова, где намеренно смешаны кириллица и латиница (признак обхода фильтра)."""
    cleaned = strip_invisible(text)
    return bool(_MIXED_WORD_RE.search(cleaned))


def extract_phones(text: str) -> list[str]:
    """Извлекает телефоны как в обычной записи, так и замаскированные прописью."""
    cleaned = strip_invisible(text).lower()
    if not cleaned:
        return []

    found: list[str] = []
    for match in _PHONE_RE.findall(cleaned):
        digits = re.sub(r"\D", "", match)
        if len(digits) == 11:
            if digits.startswith("8"):
                digits = "7" + digits[1:]
            found.append(digits)

    tokens = re.findall(r"[а-яё0-9]+", cleaned)
    digit_stream: list[str] = []
    spoken_hits = 0
    acc_val: int | None = None
    acc_stage = 0  # 0=none, 1=hundreds, 2=tens

    def _flush_acc() -> None:
        nonlocal acc_val, acc_stage
        if acc_val is not None:
            digit_stream.append(str(acc_val))
            acc_val = None
            acc_stage = 0

    def _flush_stream() -> None:
        nonlocal spoken_hits
        _flush_acc()
        if spoken_hits >= 3:
            joined = "".join(digit_stream)
            if len(joined) >= 11:
                norm = ("7" + joined[1:11]) if joined.startswith(("8", "7")) else joined[:11]
                found.append(norm)
        digit_stream.clear()
        spoken_hits = 0

    for tok in tokens:
        if tok.isdigit():
            _flush_acc()
            digit_stream.append(tok)
        elif tok in _SPOKEN_HUNDREDS:
            _flush_acc()
            acc_val = _SPOKEN_HUNDREDS[tok]
            acc_stage = 1
            spoken_hits += 1
        elif tok in _SPOKEN_TENS:
            if acc_stage == 1 and acc_val is not None:
                acc_val += _SPOKEN_TENS[tok]
                acc_stage = 2
            else:
                _flush_acc()
                acc_val = _SPOKEN_TENS[tok]
                acc_stage = 2
            spoken_hits += 1
        elif tok in _SPOKEN_TEENS:
            if acc_stage == 1 and acc_val is not None:
                acc_val += _SPOKEN_TEENS[tok]
                _flush_acc()
            else:
                _flush_acc()
                digit_stream.append(str(_SPOKEN_TEENS[tok]))
            spoken_hits += 1
        elif tok in _SPOKEN_UNITS:
            if acc_stage in (1, 2) and acc_val is not None:
                acc_val += _SPOKEN_UNITS[tok]
                _flush_acc()
            else:
                _flush_acc()
                digit_stream.append(str(_SPOKEN_UNITS[tok]))
            spoken_hits += 1
        elif tok in {"плюс", "тире", "дефис"}:
            continue
        else:
            _flush_stream()
    _flush_stream()

    seen: set[str] = set()
    unique: list[str] = []
    for p in found:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def compute_simhash(text: str) -> int:
    """Векторизованный 64-битный SimHash по символьным 4-граммам и словам (NumPy)."""
    norm = strip_invisible(text).lower()
    tokens = _TOKEN_RE.findall(norm)
    if not tokens:
        return 0
    compact = " ".join(tokens)
    features = list(tokens)
    if len(compact) >= 4:
        features.extend(compact[i : i + 4] for i in range(len(compact) - 3))

    counts = Counter(features)
    digests = b"".join(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest() for feat in counts)
    byte_arr = np.frombuffer(digests, dtype=np.uint8).reshape(-1, 8)
    bits = np.unpackbits(byte_arr, axis=1, bitorder="big").astype(np.int32)
    weights = np.fromiter(counts.values(), dtype=np.int32, count=len(counts))[:, None]
    scores = ((bits * 2 - 1) * weights).sum(axis=0)
    packed = np.packbits((scores > 0).astype(np.uint8), bitorder="big")
    return int.from_bytes(packed.tobytes(), "big")


def simhash_distance(a: int, b: int) -> int:
    """Расстояние Хэмминга между двумя 64-битными SimHash."""
    return (a ^ b).bit_count()


def extract_urls(snapshot: MessageSnapshot, extra_texts: Iterable[str] = ()) -> list[str]:
    """Извлекает все URL/инвайт-ссылки из текста, разметки, вложений и OCR/доп. текстов."""
    candidates: list[str] = []
    combined_texts = [snapshot.text, *snapshot.attachment_texts, *extra_texts]
    for raw in combined_texts:
        cleaned = strip_invisible(raw)
        if not cleaned:
            continue
        cleaned = re.sub(r"(?i)(?<!\s)(https?://)", r" \1", cleaned)
        candidates.extend(_MESSENGER_INVITE_RE.findall(cleaned))
        candidates.extend(_URL_RE.findall(cleaned))
    for url in snapshot.markup_urls:
        if url:
            candidates.append(url.strip())

    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        norm = item.lower().rstrip(".,;:!?")
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(norm)
    return unique


def extract_domain(url: str) -> str:
    """Выделяет домен (без www.) из URL или доменной строки."""
    candidate = url.strip().lower()
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    host = (parsed.netloc or "").split(":")[0].lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def is_domain_whitelisted(domain: str, whitelist_domains: Iterable[str]) -> bool:
    """Проверяет, входит ли домен или его родительский домен в белый список."""
    if not domain:
        return False
    for allowed in whitelist_domains:
        allowed_clean = allowed.strip().lower().lstrip(".")
        if not allowed_clean:
            continue
        if domain == allowed_clean or domain.endswith(f".{allowed_clean}"):
            return True
    return False


def is_marketplace_domain(domain: str) -> bool:
    """Проверяет, относится ли домен к разрешённым маркетплейсам (Ozon / Wildberries)."""
    return is_domain_whitelisted(domain, MARKETPLACE_DOMAINS)


def has_marketplace_url(urls: Iterable[str]) -> bool:
    """Возвращает True, если среди URL есть ссылка на Ozon или Wildberries."""
    return any(is_marketplace_domain(extract_domain(u)) for u in urls)


def is_marketplace_seller_url(url: str) -> bool:
    """Определяет явные ссылки на кабинет/витрину продавца или рекламную маркировку erid=."""
    candidate = url.strip().lower()
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    host = (parsed.netloc or "").split(":")[0].lower()
    if host.startswith("www."):
        host = host[4:]
    if host in _MARKETPLACE_SELLER_HOSTS:
        return True
    if not is_marketplace_domain(host):
        return False
    path = parsed.path or ""
    query = parsed.query or ""
    return "/seller/" in path or "erid=" in query or "erid=" in candidate


def should_check_with_llm(
    snapshot: MessageSnapshot,
    policy: ChatPolicy,
    *,
    extra_texts: Iterable[str] = (),
    extra_urls: Iterable[str] = (),
) -> bool:
    """Определяет, нужно ли отправлять сообщение на анализ в DeepSeek (text + vision)."""
    if policy.llm_mode == "off":
        return False

    if snapshot.image_urls:
        return True

    combined = strip_invisible(
        " ".join(p for p in (snapshot.text, *snapshot.attachment_texts, *extra_texts) if p)
    )
    if policy.llm_mode == "all":
        return bool(combined)

    if snapshot.is_forward:
        return True

    if not combined:
        return False

    if len(combined) >= 80:
        return True

    lower = combined.lower()
    folded = lower.translate(_LATIN_TO_CYRILLIC)
    translit = translit_to_cyrillic(lower)
    if extract_phones(lower) or _MENTION_SPAM_RE.search(lower) or bool(_MIXED_WORD_RE.search(combined)):
        return True
    if (
        _LLM_TRIGGER_RE.search(lower)
        or _LLM_TRIGGER_RE.search(folded)
        or _LLM_TRIGGER_RE.search(translit)
    ):
        return True
    return bool(extract_urls(snapshot, extra_texts) or any(extra_urls))


@lru_cache(maxsize=1024)
def _compile_banword_patterns(norm_word: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    folded_word = norm_word.translate(_LATIN_TO_CYRILLIC)
    return (
        re.compile(rf"(?<!\w){re.escape(norm_word)}(?!\w)"),
        re.compile(rf"(?<!\w){re.escape(folded_word)}(?!\w)"),
    )


def matches_competitor_channel(
    snapshot: MessageSnapshot,
    *,
    extra_urls: Iterable[str] = (),
    extra_texts: Iterable[str] = (),
) -> bool:
    """Проверяет текст, вложения и все ссылки на упоминание запрещённого канала «ДТП 38»."""
    raw_combined = " ".join(
        part for part in (snapshot.text, *snapshot.attachment_texts, *extra_texts) if part
    )
    cleaned_lower = strip_invisible(raw_combined).lower()
    # Не используем _LATIN_TO_CYRILLIC на всём тексте, т.к. цифра "3" заменяется на "з" ("38" -> "з8").
    translit = translit_to_cyrillic(cleaned_lower) if cleaned_lower else ""
    for pattern in _COMPETITOR_CHANNEL_PATTERNS:
        if (cleaned_lower and pattern.search(cleaned_lower)) or (translit and pattern.search(translit)):
            return True

    all_urls: list[str] = list(extract_urls(snapshot, extra_texts))
    for u in (*snapshot.markup_urls, *extra_urls):
        if u:
            all_urls.append(u)
    for url in all_urls:
        url_lower = strip_invisible(url).lower()
        for pattern in _COMPETITOR_CHANNEL_PATTERNS:
            if pattern.search(url_lower):
                return True
    return False


def check_ad(
    snapshot: MessageSnapshot,
    policy: ChatPolicy,
    *,
    custom_banwords: Iterable[str] = (),
    whitelist_domains: Iterable[str] = (),
    extra_urls: Iterable[str] = (),
    extra_texts: Iterable[str] = (),
) -> ModerationDecision:
    """Быстрая локальная проверка на стоп-слова, ссылки, обходы и явную коммерческую рекламу."""
    # 0. Запрещённый сторонний канал-конкурент («ДТП 38») блокируется всегда
    if matches_competitor_channel(snapshot, extra_urls=extra_urls, extra_texts=extra_texts):
        return ModerationDecision(
            is_violation=True,
            category="ad",
            reason="запрещённый сторонний канал (ДТП 38)",
            matched_rule="competitor_channel",
            score=10,
        )

    raw_combined = " ".join(
        part for part in (snapshot.text, *snapshot.attachment_texts, *extra_texts) if part
    )
    cleaned = strip_invisible(raw_combined)
    cleaned_lower = cleaned.lower()
    folded = cleaned_lower.translate(_LATIN_TO_CYRILLIC)
    translit = translit_to_cyrillic(cleaned_lower)

    # 1. Пользовательские стоп-слова (с кэшированными regex)
    for word in custom_banwords:
        norm_word = strip_invisible(word).lower()
        if not norm_word:
            continue
        pattern, folded_pattern = _compile_banword_patterns(norm_word)
        if (
            pattern.search(cleaned_lower)
            or folded_pattern.search(folded)
            or pattern.search(translit)
        ):
            return ModerationDecision(
                is_violation=True,
                category="ad",
                reason=f"запрещённое слово/фраза: «{norm_word}»",
                matched_rule="custom_banword",
                score=10,
            )

    # 2. Жёсткие спам-паттерны (в т.ч. в гомоглифах и транслите)
    for pattern in DEFAULT_HARD_AD_PATTERNS:
        if pattern.search(cleaned_lower) or pattern.search(folded) or pattern.search(translit):
            return ModerationDecision(
                is_violation=True,
                category="ad",
                reason="обнаружен запрещённый рекламный/спам-шаблон",
                matched_rule="hard_ad_pattern",
                score=10,
            )

    # 3. Внешние ссылки, инвайты и раскрытые/QR URL
    all_urls = list(extract_urls(snapshot, extra_texts))
    for u in extra_urls:
        if u and u not in all_urls:
            all_urls.append(u)

    effective_whitelist = list(whitelist_domains)
    if policy.allow_marketplace_links:
        effective_whitelist.extend(MARKETPLACE_DOMAINS)

    # Ссылки на кабинет/страницу продавца и явная самореклама своего товара на маркетплейсах
    if has_marketplace_url(all_urls):
        for u in all_urls:
            if is_marketplace_seller_url(u):
                return ModerationDecision(
                    is_violation=True,
                    category="ad",
                    reason="реклама витрины продавца или промо-ссылка на маркетплейс",
                    matched_rule="marketplace_self_promo",
                    score=8,
                )
        if (
            _MARKETPLACE_SELF_PROMO_RE.search(cleaned_lower)
            or _MARKETPLACE_SELF_PROMO_RE.search(folded)
            or _MARKETPLACE_SELF_PROMO_RE.search(translit)
        ):
            return ModerationDecision(
                is_violation=True,
                category="ad",
                reason="самореклама своего товара/магазина на маркетплейсе",
                matched_rule="marketplace_self_promo",
                score=8,
            )

    disallowed_urls = [
        u for u in all_urls if not is_domain_whitelisted(extract_domain(u), effective_whitelist)
    ]
    if policy.block_links and disallowed_urls:
        return ModerationDecision(
            is_violation=True,
            category="ad",
            reason=f"запрещённая ссылка ({extract_domain(disallowed_urls[0])})",
            matched_rule="disallowed_link",
            score=5,
        )

    # 4. Коммерческий скоринг (не блокирует обычные частные объявления при allow_private_ads=True)
    score = 0
    reasons: list[str] = []

    if disallowed_urls:
        score += 2
        reasons.append("ссылка")

    if _MIXED_WORD_RE.search(cleaned):
        score += 1
        reasons.append("смешанный алфавит")

    for pattern, weight, label in _COMMERCIAL_SIGNALS:
        if pattern.search(cleaned_lower) or pattern.search(folded) or pattern.search(translit):
            score += weight
            reasons.append(label)

    if not policy.allow_private_ads:
        if extract_phones(cleaned_lower):
            score += 1
            reasons.append("номер телефона")
        if _MENTION_SPAM_RE.search(cleaned_lower):
            score += 1
            reasons.append("@упоминание")
        for pattern, weight, label in _PRIVATE_OR_MIXED_SIGNALS:
            if pattern.search(cleaned_lower) or pattern.search(folded):
                score += weight
                reasons.append(label)

    if (
        policy.block_forwards_with_ads
        and snapshot.is_forward
        and (score >= 2 or disallowed_urls)
    ):
        return ModerationDecision(
            is_violation=True,
            category="ad",
            reason="рекламный репост/пересылка",
            matched_rule="forward_ad",
            score=max(score, 4),
        )

    threshold = _STRICTNESS_THRESHOLDS.get(policy.ad_strictness, 3)
    if score >= threshold:
        summary = ", ".join(reasons[:3])
        return ModerationDecision(
            is_violation=True,
            category="ad",
            reason=f"коммерческая реклама ({summary})",
            matched_rule="ad_heuristic",
            score=score,
        )

    return ModerationDecision(is_violation=False)
