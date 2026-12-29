"""Автоматический отбор региональных новостей из канала MAX и тематическая пересылка по городам."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import aiohttp
from maxapi import Bot
from maxapi.enums.message_link_type import MessageLinkType
from maxapi.types import Message, NewMessageLink
from maxapi.types.attachments import Share

from bot.ad_filter import (
    DEFAULT_HARD_AD_PATTERNS,
    MessageSnapshot,
    check_ad,
    compute_simhash,
    fold_homoglyphs,
    simhash_distance,
    strip_invisible,
)
from bot.config import AppConfig, ChatPolicy
from bot.llm_classifier import _json_loads, parse_llm_verdict
from bot.storage import ChannelNewsPost, ModerationStorage

logger = logging.getLogger(__name__)
action_logger = logging.getLogger("bot.actions")

CITY_IRKUTSK = "irkutsk"
CITY_ANGARSK = "angarsk"
CITY_SHELEKHOV = "shelekhov"
SUPPORTED_CITIES: tuple[str, ...] = (CITY_IRKUTSK, CITY_ANGARSK, CITY_SHELEKHOV)
CITY_LABELS: dict[str, str] = {
    CITY_IRKUTSK: "Иркутск",
    CITY_ANGARSK: "Ангарск",
    CITY_SHELEKHOV: "Шелехов",
}

DIGEST_NONE = "none"
DIGEST_FUEL = "fuel"
DIGEST_EVENING_TRAFFIC = "evening_traffic"
DIGEST_OTHER = "other_digest"
_VALID_DIGEST_TYPES = frozenset({DIGEST_NONE, DIGEST_FUEL, DIGEST_EVENING_TRAFFIC, DIGEST_OTHER})

_CITY_ALIASES: dict[str, str] = {
    "irkutsk": CITY_IRKUTSK,
    "иркутск": CITY_IRKUTSK,
    "angarsk": CITY_ANGARSK,
    "ангарск": CITY_ANGARSK,
    "shelekhov": CITY_SHELEKHOV,
    "шелехов": CITY_SHELEKHOV,
}

# Строки подписи/футера канала, которые нельзя учитывать при проверке географии
_FOOTER_LINE_RE = re.compile(
    r"(?i)(?:"
    r"подписаться\s+в\s+max|"
    r"подписывай(?:ся|тесь)|"
    r"подпишись\s+на|"
    r"автомобилисты\s*\|\s*(?:иркутск|ангарск|шелехов|приангарь|подписаться)|"
    r"на\s+кол[её]сах\s*\|\s*подписаться|"
    r"прислать\s+новость|"
    r"предложить\s+новость|"
    r"наш\s+канал\s+в\s+max|"
    r"^(?:🚗|🚙|📢|👉|📲|\s)*(?:https?://)?(?:max\.ru|t\.me)/\S+\s*$"
    r")"
)
_HASHTAG_LINE_RE = re.compile(r"^\s*(?:#[\wа-яА-ЯёЁ\-]+\s*)+$")
_HASHTAG_TOKEN_RE = re.compile(r"#[\wа-яА-ЯёЁ\-]+")
_INLINE_SIGNATURE_RE = re.compile(
    r"(?i)(?:🚗\s*)?(?:автомобилисты\s*\|\s*(?:иркутск|подписаться)|на\s+кол[её]сах\s*\|\s*подписаться)[^\n]*$"
)

# Явные маркеры рекламных/партнёрских интеграций в канале
_CHANNEL_AD_RE = re.compile(
    r"(?i)(?:"
    r"\berid\s*[:=]|"
    r"реклама\s*[\.,]?\s*(?:ооо|ип|ао|пао|инн)|"
    r"на\s+правах\s+рекламы|"
    r"партн[её]рск(?:ий|ая)\s+(?:материал|публикация)|"
    r"\bпромокод[уаом]?\b|"
    r"\bрозыгрыш\b|"
    r"спонсор\s+(?:выпуска|рубрики|поста)"
    r")"
)

# Шаблонные общероссийские рубрики без привязки к региону
_GENERIC_RUBRIC_RE = re.compile(
    r"(?i)(?:"
    r"напоминание\s+о\s+штрафе|"
    r"честный\s+отзыв\s+владельца|"
    r"дромчанин\s+рассказал|"
    r"вопрос\s+из\s+билетов\s+пдд|"
    r"разбор\s+пдд"
    r")"
)

# --- Классификация дайджестов ---
_FUEL_TAGS = frozenset({"#топливо", "#ценынабензин", "#азс38", "#топливныйдайджест"})
_FUEL_DIGEST_RE = re.compile(
    r"(?i)(?:"
    r"топливн\w*\s+(?:дайджест|обзор|сводк)|"
    r"дайджест\s+(?:цен\s+на\s+)?(?:топлив|бензин)|"
    r"цены\s+на\s+(?:топлив\w*|бензин)\s+(?:на\s+азс|в\s+иркутск)"
    r")"
)
_FUEL_GRADES_RE = re.compile(r"(?i)\b(?:аи[\-\s]?92|аи[\-\s]?95|аи[\-\s]?98|аи[\-\s]?100|дт|дизель\w*)\b")
_LOCAL_AZS_RE = re.compile(r"(?i)\b(?:роснефт\w*|крайснефт\w*|брк|омни)\b")
_FUEL_PRICE_RE = re.compile(r"(?i)(?:руб(?:л\w*|\.)?|₽|подорож\w*|подешев\w*|цен[аыу]|копеек)")

_MORNING_DIGEST_TAGS = frozenset(
    {"#утроиркутск", "#утро38", "#утроангарск", "#утрошелехов", "#утронаколёсах", "#утронаколесах"}
)
_MORNING_DIGEST_RE = re.compile(
    r"(?i)(?:"
    r"утро\s+на\s+кол[её]сах|"
    r"утренн(?:ий|яя|ее)\s+(?:дайджест|сводк\w*|обзор|пробк\w*|трафик)|"
    r"доброе\s+утро[^\n]{0,80}(?:пробк|мост|дорог)"
    r")"
)

_NOON_DIGEST_TAGS = frozenset({"#обедиркутск", "#обед38", "#деньиркутск", "#день38", "#обед"})
_NOON_DIGEST_RE = re.compile(
    r"(?i)(?:"
    r"обеденн(?:ый|ая|ое)\s+(?:дайджест|сводк\w*|обзор|пробк\w*|трафик|спад)|"
    r"дневн(?:ой|ая|ое)\s+(?:дайджест|сводк\w*|обзор|пробк\w*|трафик)|"
    r"день\s+на\s+(?:дорогах|кол[её]сах)"
    r")"
)

_NIGHT_DIGEST_TAGS = frozenset({"#итогидня38", "#итогидня", "#ночьиркутск"})
_NIGHT_DIGEST_RE = re.compile(
    r"(?i)(?:"
    r"итоги\s+дня(?:\s+на\s+дорогах)?|"
    r"вечерний\s+час\s+пик\s+официально\s+закрыт|"
    r"ночн(?:ой|ая|ое)\s+(?:дайджест|сводк\w*|обзор)|"
    r"спокойного\s+вечера\s+и\s+безопасных\s+ночных"
    r")"
)

_TRAFFIC_DIGEST_RE = re.compile(
    r"(?i)(?:"
    r"пробки\s+и\s+трафик|"
    r"пробки\s*:\s*\d+\s*из\s*10|"
    r"сводк[аи]\s+пробок|"
    r"вечерн(?:ий|яя)\s+(?:дайджест|сводк\w*)[^\n]{0,60}(?:пробк|трафик|дорог)"
    r")"
)
_EVENING_TRAFFIC_TAGS = frozenset({"#вечериркутск", "#вечер38", "#вечернийдайджест"})
_EVENING_TRAFFIC_MARKER_RE = re.compile(
    r"(?i)(?:"
    r"вечерн(?:ий|яя|ее|ие)\s+(?:затор\w*|пробк\w*|час\s+пик|дайджест|трафик|сводк\w*)|"
    r"вечерний\s+выезд|"
    r"к\s+вечеру[^\n]{0,60}пробк"
    r")"
)
_GENERIC_DIGEST_RE = re.compile(
    r"(?i)(?:"
    r"\bдайджест\w*\b|"
    r"итоги\s+(?:недели|месяца)|"
    r"главное\s+за\s+(?:день|неделю|месяц)|"
    r"подборка\s+(?:новостей|событий|дтп)|"
    r"сводка\s+(?:за\s+день|за\s+неделю|дня|недели)"
    r")"
)

# --- Географические маркеры по целевым городам ---
_IRKUTSK_REGION_MARKER_RE = re.compile(
    r"(?i)(?:иркутск\w*\s+област|приангарь|крайснефть|\bбрк\b|\bомни\b|#азс38|#дороги38|#пробки38)"
)

_IRKUTSK_CITY_RE = re.compile(
    r"(?i)(?:"
    r"\bиркутск(?:а|у|ом|е)?\b(?!\s+област)|"
    r"\bиркутян\w*\b|"
    r"академическ\w+\s+мост|глазковск\w+\s+мост|иннокентьевск\w+\s+мост|плотин\w+\s+гэс|"
    r"маратовск\w+\s+(?:кольц|развязк)|байкальск\w+\s+кольц|сквер\w*\s+кирова|"
    r"ново[\-\s]ленин|второ\w+\s+иркутск|иркутск[\-\s]2|синюшин\w+\s+гор|"
    r"свердловск\w+\s+округ|ленинск\w+\s+округ|октябрьск\w+\s+округ|правобережн\w+\s+округ|"
    r"хомутов[оае]|грановщин|\bурик[еа]?\b|карлук|мамон[ыах]|максимовщин|пивоварих|"
    r"(?:р\.?\s*п\.?\s*|пос\w*\s+|в\s+)марков[ао]|марковск\w+\s+мо\b|"
    r"(?:байкальск|качугск|александровск|голоустненск)\w+\s+тракт"
    r")"
)

_ANGARSK_CITY_RE = re.compile(
    r"(?i)(?:"
    r"\bангарск\w*(?!\s+перевал)|"
    r"\bангарчан\w*\b|"
    r"\bмегет\w*\b|\bкито[йяею]\b|савватеевк\w*|одинск\w*"
    r")"
)

_SHELEKHOV_CITY_RE = re.compile(
    r"(?i)(?:"
    r"\bшелехов\w*|"
    r"\bшелеховчан\w*\b|"
    r"\bбаклаш\w*\b|введенщин\w*|\bолх[аиеу]\b|больш\w+\s+луг|чист\w+\s+ключ"
    r")"
)

# Триггеры живого отклика аудитории для локального расчёта интересности
_HIGH_ENGAGEMENT_SIGNALS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (
        re.compile(
            r"(?i)(?:бензин|топлив|аи[\-\s]?9[258]|аи[\-\s]?100|дизель|\bдт\b|азс|заправк).*"
            r"(?:подорож|выросл|цен[аы]|руб)|"
            r"(?:подорож|выросл\w+\s+цен).*(?:бензин|топлив|аи[\-\s]?9[258]|дизель|азс)",
            re.DOTALL,
        ),
        0.35,
        "цены на топливо",
    ),
    (
        re.compile(r"(?i)\b(?:камер\w*|радар\w*|комплекс\w*\s+фиксац|выделенк\w*|платн\w+\s+парковк)"),
        0.26,
        "камеры и контроль на дорогах",
    ),
    (
        re.compile(
            r"(?i)\b(?:перекры\w+|пробк[аиу]|затор\w*|закры\w+\s+движен|ремонт\w*\s+(?:дорог|мост|путепровод|улиц)|"
            r"огранич\w+\s+движен|развязк\w*|ям[аыу]\s+на\s+дорог|провалил\w*\s+асфальт)"
        ),
        0.26,
        "дорожная обстановка и перекрытия",
    ),
    (
        re.compile(
            r"(?i)\b(?:дтп|авари[яию]|столкнул\w+|влетел\w+|перевернул\w+|сбил\w*|пьян\w+\s+водител|"
            r"без\s+прав|погон[яи]|сгорел\w*|загорел\w*)"
        ),
        0.22,
        "резонансное происшествие/ДТП",
    ),
    (
        re.compile(
            r"(?i)\b(?:голол[её]д|снегопад|метель|штормов\w+|ливень|затопил\w+|туман|мороз|непогод)"
        ),
        0.20,
        "погода и условия на трассе",
    ),
    (
        re.compile(r"(?i)(?:\?|как\s+считаете|а\s+вы\s+как|что\s+думаете|согласны)"),
        0.10,
        "вопрос к аудитории",
    ),
)

_NEWS_SYSTEM_PROMPT = (
    "Ты главный редактор трёх городских автомобильных чатов в мессенджере MAX:\n"
    "• irkutsk («Автомобилисты | Иркутск»)\n"
    "• angarsk («Автомобилисты | Ангарск»)\n"
    "• shelekhov («Автомобилисты | Шелехов»)\n\n"
    "Твоя задача — оценить пост из канала и решить, в какой город (или города) он относится, "
    "не является ли он запрещённым дайджестом или рекламой, и насколько он интересен водителям "
    "(лимит — не более 2 лучших новостей в день на группу; если подходящих нет — лучше не пересылать ничего).\n\n"
    "СТРОГИЕ ПРАВИЛА:\n"
    "1. cities — массив целевых городов ТОЛЬКО из списка [\"irkutsk\", \"angarsk\", \"shelekhov\"]:\n"
    "   - \"irkutsk\": новости непосредственно об Иркутске (улицы, мосты, районы, ДТП, пробки, ближайшие пригороды Иркутска).\n"
    "   - \"angarsk\": новости непосредственно об Ангарске (Ангарский округ, улицы, ДТП, трасса Иркутск–Ангарск).\n"
    "   - \"shelekhov\": новости непосредственно о Шелехове (Шелеховский район, улицы, ДТП, трасса Иркутск–Шелехов).\n"
    "   - Если новость про ДРУГОЙ далёкий город Иркутской области (Нижнеилимск, Братск, Свирск, Зима, Новая Игирма, Залари, "
    "Усолье-Сибирское, Черемхово, Тулун, Тайшет, Усть-Илимск, Усть-Кут, Бодайбо и т.п.) — "
    "указывай [\"irkutsk\", \"angarsk\", \"shelekhov\"] ТОЛЬКО если событие прямо касается федеральных трасс "
    "(Р-255 «Сибирь», Р-258 «Байкал»), цен на топливо, региональной непогоды/гололёда или областных законов для водителей. "
    "Локальные происшествия в далёких районах области без влияния на Иркутск/Ангарск/Шелехов -> cities: [].\n"
    "   - Если новость не про Иркутскую область: общероссийские законы/ПДД/штрафы, автообзоры, отзывы владельцев, "
    "историю авто или другие регионы -> cities: [].\n"
    "   - Если событие касается двух городов (например, ДТП на трассе между Иркутском и Ангарском) -> укажи оба; "
    "если трасса/событие затрагивает все три города -> укажи все три.\n"
    "2. digest_type — тип дайджеста:\n"
    "   - \"fuel\": топливный дайджест / обзор цен на бензин и дизель на АЗС Иркутской области (разрешён для всех трёх городов: "
    "[\"irkutsk\", \"angarsk\", \"shelekhov\"]).\n"
    "   - \"evening_traffic\": вечерний дайджест с пробками в Иркутске (разрешён ТОЛЬКО для [\"irkutsk\"], "
    "никогда для angarsk/shelekhov!).\n"
    "   - \"other_digest\": утренний («Утро на колёсах»), обеденный/дневной дайджест пробок, ночной («Итоги дня на дорогах»), "
    "итоги недели или любой другой дайджест -> ЗАПРЕЩЁН везде (cities: [], interest_score: 0.0).\n"
    "   - \"none\": обычная отдельная новость.\n"
    "3. is_ad (true/false): Любая коммерческая реклама, промокод, розыгрыш, услуги СТО/автоподбора/магазина, "
    "партнёрский пост или самореклама -> true.\n"
    "4. interest_score (0.0..1.0): Насколько новость интересная и полезная для живого обсуждения:\n"
    "   - 0.85..1.00: Топливный дайджест, серьёзные вечерние пробки Иркутска (6+ баллов), новые камеры, перекрытия мостов/улиц, "
    "резонансные ДТП, гололёд/непогода.\n"
    "   - 0.65..0.84: Заметные городские ДТП, розыск очевидцев, рейды ГИБДД, важные изменения дорожного движения в конкретном городе.\n"
    "   - 0.45..0.64: Обычные местные новости и происшествия, полезные или интересные водителям (ДТП без пострадавших, "
    "ремонт и чистка дорог, коммунальные работы, изменения маршрутов, областные новости для автомобилистов).\n"
    "   - 0.00..0.44: Скучные отчёты, шаблонные памятки ГИБДД (например, «ремень безопасности — не формальность»), сухая бюрократия, незначительные заметки, запрещённые дайджесты.\n\n"
    "Отвечай СТРОГО одним JSON-объектом без markdown-обёртки:\n"
    '{"cities": ["irkutsk"|"angarsk"|"shelekhov"], "digest_type": "none"|"fuel"|"evening_traffic"|"other_digest", '
    '"is_ad": true/false, "interest_score": 0.0..1.0, "reason": "краткое пояснение на русском до 14 слов"}'
)


@dataclass(slots=True)
class NewsEvaluation:
    """Результат оценки одного поста из канала."""

    is_irkutsk_related: bool
    is_ad: bool
    interest_score: float
    source: str  # "llm" | "heuristic" | "local"
    reason: str
    target_cities: tuple[str, ...] = ()
    digest_type: str = DIGEST_NONE

    def is_eligible(self, min_score: float) -> bool:
        return (
            bool(self.target_cities)
            and self.digest_type != DIGEST_OTHER
            and not self.is_ad
            and self.interest_score >= min_score
        )


@dataclass(slots=True)
class ForwardedNewsItem:
    """Факт успешной пересылки одной новости в конкретный городской чат."""

    chat_id: int
    city: str
    post: ChannelNewsPost


def infer_chat_city(title: str) -> str | None:
    """Определяет целевой город (irkutsk / angarsk / shelekhov) по названию чата."""
    low = strip_invisible(title).lower()
    if not low:
        return None
    if "ангарск" in low or "angarsk" in low:
        return CITY_ANGARSK
    if "шелехов" in low or "shelekhov" in low:
        return CITY_SHELEKHOV
    if ("иркутск" in low or "irkutsk" in low) and "иркутская област" not in low:
        return CITY_IRKUTSK
    return None


def extract_post_hashtags(raw_text: str) -> tuple[str, ...]:
    """Извлекает все хештеги поста (игнорируя строки подписи канала)."""
    if not raw_text:
        return ()
    tags: list[str] = []
    for line in raw_text.replace("\r\n", "\n").split("\n"):
        norm_line = strip_invisible(line)
        if _FOOTER_LINE_RE.search(norm_line):
            continue
        for tok in _HASHTAG_TOKEN_RE.findall(norm_line):
            tags.append(tok.lower())
    return tuple(dict.fromkeys(tags))


def strip_channel_footer(raw_text: str) -> str:
    """Убирает подпись канала и финальные блоки хештегов, чтобы не путать гео-фильтр."""
    if not raw_text:
        return ""
    lines = [line.rstrip() for line in raw_text.replace("\r\n", "\n").split("\n")]

    while lines:
        last = strip_invisible(lines[-1])
        if not last:
            lines.pop()
            continue
        if _HASHTAG_LINE_RE.match(last) or _FOOTER_LINE_RE.search(last):
            lines.pop()
            continue
        break

    cleaned_lines: list[str] = []
    for line in lines:
        norm_line = strip_invisible(line)
        if _FOOTER_LINE_RE.search(norm_line):
            continue
        cleaned_lines.append(line.strip())

    joined = "\n".join(cleaned_lines).strip()
    joined = _INLINE_SIGNATURE_RE.sub("", joined).strip()
    return joined


def extract_channel_message_text(message: Message) -> tuple[str, bool]:
    """Извлекает полный текст поста канала и флаг наличия медиавложений."""
    if not message.body:
        return "", False

    parts: list[str] = []
    if message.body.text:
        parts.append(message.body.text)

    has_media = False
    for att in message.body.attachments or []:
        att_type = str(getattr(att, "type", "")).lower()
        if att_type in {"image", "video", "file", "audio", "sticker"}:
            has_media = True
        if isinstance(att, Share):
            for share_part in (att.title, att.description):
                if share_part:
                    parts.append(share_part)

    return "\n".join(p for p in parts if p).strip(), has_media


def classify_digest_kind(
    raw_text: str,
    clean_text: str | None = None,
    published_at: float | None = None,
) -> str:
    """Классифицирует дайджесты канала: none | fuel | evening_traffic | other_digest."""
    body = clean_text if clean_text is not None else strip_channel_footer(raw_text)
    lower_body = strip_invisible(body).lower()
    tags = set(extract_post_hashtags(raw_text))

    # 1. Топливный дайджест — разрешён для всех трёх городских групп
    if tags & _FUEL_TAGS or _FUEL_DIGEST_RE.search(lower_body):
        return DIGEST_FUEL
    fuel_grades = {m.lower().replace(" ", "").replace("-", "") for m in _FUEL_GRADES_RE.findall(lower_body)}
    local_azs = {m.lower()[:5] for m in _LOCAL_AZS_RE.findall(lower_body)}
    if _FUEL_PRICE_RE.search(lower_body) and (len(fuel_grades) >= 2 or len(local_azs) >= 2):
        return DIGEST_FUEL

    # 2. Явно запрещённые дайджесты: утренний, обеденный/дневной, ночной/итоги дня
    if tags & _MORNING_DIGEST_TAGS or _MORNING_DIGEST_RE.search(lower_body):
        return DIGEST_OTHER
    if tags & _NOON_DIGEST_TAGS or _NOON_DIGEST_RE.search(lower_body):
        return DIGEST_OTHER
    if tags & _NIGHT_DIGEST_TAGS or _NIGHT_DIGEST_RE.search(lower_body):
        return DIGEST_OTHER

    # 3. Дорожный дайджест с пробками: разрешаем ТОЛЬКО вечерний (и только для Иркутска).
    #    Экстренные новости о дневных пробках (например, «9 баллов в обед» с #пробки38) НЕ считаем запрещённым дайджестом.
    is_traffic_digest = bool(
        _TRAFFIC_DIGEST_RE.search(lower_body)
        or bool(tags & _EVENING_TRAFFIC_TAGS)
        or (
            "#пробки38" in tags
            and (
                _EVENING_TRAFFIC_MARKER_RE.search(lower_body)
                or _NOON_DIGEST_RE.search(lower_body)
                or _MORNING_DIGEST_RE.search(lower_body)
            )
        )
    )
    if is_traffic_digest:
        is_evening = bool(tags & _EVENING_TRAFFIC_TAGS or _EVENING_TRAFFIC_MARKER_RE.search(lower_body))
        if not is_evening and published_at is not None:
            hour = datetime.fromtimestamp(published_at).hour
            if 16 <= hour < 21:
                is_evening = True
        return DIGEST_EVENING_TRAFFIC if is_evening else DIGEST_OTHER

    # 4. Любые другие дайджесты/подборки/итоги недели
    if _GENERIC_DIGEST_RE.search(lower_body):
        return DIGEST_OTHER

    return DIGEST_NONE


def detect_target_cities_heuristic(
    raw_text: str,
    clean_text: str,
    digest_type: str,
) -> tuple[str, ...]:
    """Определяет целевые города (irkutsk, angarsk, shelekhov) локальной эвристикой."""
    if digest_type == DIGEST_OTHER:
        return ()

    tags = set(extract_post_hashtags(raw_text))
    compact = strip_invisible(clean_text)
    lower = compact.lower()
    folded = fold_homoglyphs(compact)

    if digest_type == DIGEST_EVENING_TRAFFIC:
        has_irk_context = bool(
            tags & _EVENING_TRAFFIC_TAGS
            or "#пробки38" in tags
            or "#иркутск" in tags
            or _IRKUTSK_CITY_RE.search(lower)
            or _IRKUTSK_CITY_RE.search(folded)
            or _IRKUTSK_REGION_MARKER_RE.search(lower)
        )
        return (CITY_IRKUTSK,) if has_irk_context else ()

    if digest_type == DIGEST_FUEL:
        if (
            "#азс38" in tags
            or _IRKUTSK_REGION_MARKER_RE.search(lower)
            or _IRKUTSK_REGION_MARKER_RE.search(folded)
            or _IRKUTSK_CITY_RE.search(lower)
            or _ANGARSK_CITY_RE.search(lower)
            or _SHELEKHOV_CITY_RE.search(lower)
        ):
            return SUPPORTED_CITIES
        return ()

    cities: list[str] = []
    if "#иркутск" in tags or _IRKUTSK_CITY_RE.search(lower) or _IRKUTSK_CITY_RE.search(folded):
        cities.append(CITY_IRKUTSK)
    if "#ангарск" in tags or _ANGARSK_CITY_RE.search(lower) or _ANGARSK_CITY_RE.search(folded):
        cities.append(CITY_ANGARSK)
    if "#шелехов" in tags or _SHELEKHOV_CITY_RE.search(lower) or _SHELEKHOV_CITY_RE.search(folded):
        cities.append(CITY_SHELEKHOV)
    if not cities and (
        _IRKUTSK_REGION_MARKER_RE.search(lower) or _IRKUTSK_REGION_MARKER_RE.search(folded)
    ):
        return SUPPORTED_CITIES
    return tuple(cities)


def _normalize_city_list(raw_cities: Any) -> tuple[str, ...]:
    if not isinstance(raw_cities, (list, tuple)):
        return ()
    result: list[str] = []
    for item in raw_cities:
        mapped = _CITY_ALIASES.get(str(item).strip().lower())
        if mapped and mapped not in result:
            result.append(mapped)
    return tuple(result)


def evaluate_news_heuristic(
    clean_text: str,
    *,
    raw_text: str | None = None,
    published_at: float | None = None,
) -> NewsEvaluation:
    """Локальная эвристическая оценка новости (префильтр рекламы/дайджестов и fallback без LLM)."""
    compact = strip_invisible(clean_text)
    if len(compact) < 25:
        return NewsEvaluation(
            is_irkutsk_related=False,
            is_ad=False,
            interest_score=0.0,
            source="local",
            reason="слишком короткий или пустой текст",
            target_cities=(),
            digest_type=DIGEST_NONE,
        )

    folded = fold_homoglyphs(compact)
    lower = compact.lower()

    if _CHANNEL_AD_RE.search(lower) or _CHANNEL_AD_RE.search(folded):
        return NewsEvaluation(
            is_irkutsk_related=False,
            is_ad=True,
            interest_score=0.0,
            source="local",
            reason="рекламная маркировка или промо-пост",
            target_cities=(),
            digest_type=DIGEST_NONE,
        )

    for hard_pat in DEFAULT_HARD_AD_PATTERNS:
        if hard_pat.search(lower) or hard_pat.search(folded):
            return NewsEvaluation(
                is_irkutsk_related=False,
                is_ad=True,
                interest_score=0.0,
                source="local",
                reason="рекламный/спам-шаблон",
                target_cities=(),
                digest_type=DIGEST_NONE,
            )

    ad_check = check_ad(
        MessageSnapshot(chat_id=0, user_id=0, message_id="ch", text=compact),
        ChatPolicy(chat_id=0, block_links=False, allow_private_ads=True, ad_strictness="medium"),
    )
    if ad_check.is_violation:
        return NewsEvaluation(
            is_irkutsk_related=False,
            is_ad=True,
            interest_score=0.0,
            source="local",
            reason=f"рекламный пост ({ad_check.reason})",
            target_cities=(),
            digest_type=DIGEST_NONE,
        )

    full_raw = raw_text if raw_text is not None else clean_text
    digest_type = classify_digest_kind(full_raw, compact, published_at)
    if digest_type == DIGEST_OTHER:
        return NewsEvaluation(
            is_irkutsk_related=False,
            is_ad=False,
            interest_score=0.0,
            source="local",
            reason="запрещённый дайджест (утренний/обеденный/итоги дня)",
            target_cities=(),
            digest_type=DIGEST_OTHER,
        )

    if _GENERIC_RUBRIC_RE.search(lower) and len(compact) < 220:
        return NewsEvaluation(
            is_irkutsk_related=False,
            is_ad=False,
            interest_score=0.3,
            source="heuristic",
            reason="общая шаблонная рубрика",
            target_cities=(),
            digest_type=DIGEST_NONE,
        )

    target_cities = detect_target_cities_heuristic(full_raw, compact, digest_type)
    if not target_cities:
        return NewsEvaluation(
            is_irkutsk_related=False,
            is_ad=False,
            interest_score=0.2,
            source="heuristic",
            reason="нет привязки к Иркутску, Ангарску или Шелехову",
            target_cities=(),
            digest_type=digest_type,
        )

    score = 0.55
    matched_topics: list[str] = []
    for pat, weight, label in _HIGH_ENGAGEMENT_SIGNALS:
        if pat.search(lower):
            score += weight
            matched_topics.append(label)

    if digest_type == DIGEST_FUEL:
        score = max(score, 0.88)
        if "топливный дайджест" not in matched_topics:
            matched_topics.insert(0, "топливный дайджест")
    elif digest_type == DIGEST_EVENING_TRAFFIC:
        score = max(score, 0.72)
        if "вечерний дайджест пробок" not in matched_topics:
            matched_topics.insert(0, "вечерний дайджест пробок")

    if 80 <= len(compact) <= 1200:
        score += 0.05

    final_score = round(min(0.98, score), 2)
    city_names = ", ".join(CITY_LABELS.get(c, c) for c in target_cities)
    reason = (
        f"{city_names}: " + ", ".join(matched_topics[:2])
        if matched_topics
        else f"городская новость ({city_names})"
    )
    return NewsEvaluation(
        is_irkutsk_related=True,
        is_ad=False,
        interest_score=final_score,
        source="heuristic",
        reason=reason,
        target_cities=target_cities,
        digest_type=digest_type,
    )


def is_within_active_hours(local_dt: datetime, start_hour: int, end_hour: int) -> bool:
    """Проверяет, попадает ли локальное время в разрешённое дневное окно публикации."""
    s = max(0, min(23, start_hour))
    e = max(0, min(24, end_hour))
    if s == e:
        return True
    if s < e:
        return s <= local_dt.hour < e
    return local_dt.hour >= s or local_dt.hour < e


def local_midnight_timestamp(now_ts: float | None = None) -> float:
    """Возвращает Unix-время начала текущих локальных суток (00:00:00)."""
    dt = datetime.fromtimestamp(now_ts) if now_ts is not None else datetime.now()
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.timestamp()


def get_active_news_slot(
    local_dt: datetime,
    config: AppConfig,
) -> tuple[str, float, float, int] | None:
    """Для режима 2 новости/день возвращает активное окно: (имя, начало_ts, конец_ts, max_age_hours)."""
    if config.news_daily_limit != 2:
        return None
    hour = local_dt.hour
    day_base = local_dt.replace(minute=0, second=0, microsecond=0)
    if config.news_morning_start <= hour < config.news_morning_end:
        start_ts = day_base.replace(hour=config.news_morning_start).timestamp()
        end_ts = day_base.replace(hour=config.news_morning_end).timestamp()
        return ("morning", start_ts, end_ts, config.news_morning_max_age_hours)
    if config.news_evening_start <= hour < config.news_evening_end:
        start_ts = day_base.replace(hour=config.news_evening_start).timestamp()
        end_ts = day_base.replace(hour=config.news_evening_end).timestamp()
        return ("evening", start_ts, end_ts, config.news_max_age_hours)
    return None


class NewsForwarder:
    """Отбирает до 2 тематических новостей в день на каждую группу (Иркутск, Ангарск, Шелехов)."""

    def __init__(
        self,
        config: AppConfig,
        storage: ModerationStorage,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self.storage = storage
        self._rng = rng or random.Random()
        self._lock = asyncio.Lock()
        self._session: aiohttp.ClientSession | None = None
        self._timeout = aiohttp.ClientTimeout(total=max(5.0, config.llm_timeout_seconds))
        self._last_sync_mono = 0.0
        self._chat_city_cache: dict[int, str] = dict(config.news_chat_topics)

    @property
    def is_configured(self) -> bool:
        return (
            self.config.news_source_channel_id is not None
            and len(self.config.news_target_chat_ids) > 0
        )

    @property
    def is_llm_configured(self) -> bool:
        return bool(self.config.openai_api_key)

    def is_source_channel(self, chat_id: int | None) -> bool:
        return (
            chat_id is not None
            and self.config.news_source_channel_id is not None
            and chat_id == self.config.news_source_channel_id
        )

    def get_chat_city_sync(
        self,
        chat_id: int,
        chat_titles: dict[int, str] | None = None,
    ) -> str | None:
        """Возвращает город чата из конфига, кэша, переданных заголовков или known_chats."""
        if chat_id in self._chat_city_cache:
            return self._chat_city_cache[chat_id]
        if chat_id in self.config.news_chat_topics:
            mapped = self.config.news_chat_topics[chat_id]
            self._chat_city_cache[chat_id] = mapped
            return mapped
        if chat_titles and chat_id in chat_titles:
            inferred = infer_chat_city(chat_titles[chat_id])
            if inferred:
                self._chat_city_cache[chat_id] = inferred
                return inferred
        for kc in self.storage.list_known_chats():
            if kc.chat_id == chat_id:
                inferred = infer_chat_city(kc.title)
                if inferred:
                    self._chat_city_cache[chat_id] = inferred
                    return inferred
                break
        return None

    async def _resolve_target_chat_city(self, bot: Bot, chat_id: int) -> str | None:
        city = self.get_chat_city_sync(chat_id)
        if city is not None:
            return city
        get_chat = getattr(bot, "get_chat_by_id", None)
        if callable(get_chat):
            try:
                chat_obj = await get_chat(chat_id)
                title = getattr(chat_obj, "title", None)
                if title:
                    self.storage.upsert_known_chat(chat_id, str(title))
                    city = infer_chat_city(str(title))
                    if city:
                        self._chat_city_cache[chat_id] = city
                        return city
            except Exception as exc:
                logger.debug("Не удалось определить тематику чата %s по API: %s", chat_id, exc)
        return None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=10, ttl_dns_cache=300)
            self._session = aiohttp.ClientSession(timeout=self._timeout, connector=connector)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    def compute_next_interval_seconds(self) -> float:
        """Возвращает случайный интервал между пересылками в один чат (например, 180 ± 30 минут)."""
        base_sec = max(1, self.config.news_interval_minutes) * 60.0
        jitter_sec = max(0, self.config.news_interval_jitter_minutes) * 60.0
        low = max(60.0, base_sec - jitter_sec)
        high = max(low, base_sec + jitter_sec)
        return self._rng.uniform(low, high)

    async def evaluate_post_text(
        self,
        clean_text: str,
        channel_id: int,
        *,
        raw_text: str | None = None,
        published_at: float | None = None,
    ) -> NewsEvaluation:
        """Оценивает пост: строгий локальный фильтр рекламы/дайджестов + DeepSeek (или эвристика)."""
        full_raw = raw_text if raw_text is not None else clean_text
        local_eval = evaluate_news_heuristic(clean_text, raw_text=full_raw, published_at=published_at)
        if local_eval.source == "local" or local_eval.is_ad or local_eval.digest_type == DIGEST_OTHER:
            return local_eval

        if not self.is_llm_configured:
            return local_eval

        tags = extract_post_hashtags(full_raw)
        user_lines = [f"Текст поста из канала (подпись канала удалена):\n\n{clean_text[:3000]}"]
        if tags:
            user_lines.append("Хештеги поста: " + " ".join(tags[:12]))
        if local_eval.digest_type != DIGEST_NONE:
            user_lines.append(f"Предварительно определённый тип дайджеста: {local_eval.digest_type}")

        payload = {
            "model": self.config.openai_model,
            "temperature": 0.1,
            "max_tokens": 240,
            "messages": [
                {"role": "system", "content": _NEWS_SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(user_lines)},
            ],
        }
        reasoning_effort = (self.config.llm_reasoning_effort or "").strip()
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        endpoint = f"{self.config.openai_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        try:
            session = await self._get_session()
            async with session.post(endpoint, json=payload, headers=headers) as resp:
                raw_body = await resp.text()
                if resp.status >= 400:
                    logger.warning("Ошибка DeepSeek при отборе новости (%s): %s", resp.status, raw_body[:250])
                    return local_eval
                data = _json_loads(raw_body)
        except Exception as exc:
            logger.warning("Сбой обращения к DeepSeek при отборе новости: %r", exc)
            return local_eval
        latency_ms = int((time.perf_counter() - t0) * 1000)

        choices = data.get("choices") or []
        if not choices:
            return local_eval

        content = choices[0].get("message", {}).get("content", "")
        verdict = parse_llm_verdict(content)
        if not verdict:
            logger.debug("Не удалось распарсить JSON оценки новости: %s", content[:200])
            return local_eval

        usage = data.get("usage") or {}
        self.storage.record_llm_metric(
            chat_id=channel_id,
            model=self.config.openai_model,
            cache_hit=False,
            latency_ms=latency_ms,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            is_violation=False,
            has_image=False,
        )

        is_ad = bool(verdict.get("is_ad", False))
        raw_digest = str(verdict.get("digest_type") or DIGEST_NONE).strip().lower()
        llm_digest = raw_digest if raw_digest in _VALID_DIGEST_TYPES else DIGEST_NONE
        # Жёсткие инварианты по дайджестам
        if local_eval.digest_type == DIGEST_OTHER or llm_digest == DIGEST_OTHER:
            digest_type = DIGEST_OTHER
        elif local_eval.digest_type == DIGEST_EVENING_TRAFFIC or llm_digest == DIGEST_EVENING_TRAFFIC:
            digest_type = DIGEST_EVENING_TRAFFIC
        elif local_eval.digest_type == DIGEST_FUEL or llm_digest == DIGEST_FUEL:
            digest_type = DIGEST_FUEL
        else:
            digest_type = DIGEST_NONE

        cities = _normalize_city_list(verdict.get("cities"))
        # Обратная совместимость если LLM вернул старое поле is_irkutsk_related без cities
        if not cities and "cities" not in verdict and bool(verdict.get("is_irkutsk_related", False)):
            cities = local_eval.target_cities
        # Областные новости без привязки к конкретному городу -> все три городских чата
        if (
            not cities
            and not is_ad
            and digest_type == DIGEST_NONE
            and local_eval.target_cities == SUPPORTED_CITIES
            and not _GENERIC_RUBRIC_RE.search(clean_text.lower())
        ):
            cities = SUPPORTED_CITIES

        if digest_type == DIGEST_OTHER:
            cities = ()
        elif digest_type == DIGEST_EVENING_TRAFFIC:
            # Вечерний дайджест с пробками разрешён ТОЛЬКО для «Автомобилисты | Иркутск»
            cities = (CITY_IRKUTSK,) if (CITY_IRKUTSK in cities or local_eval.target_cities) else ()
        elif digest_type == DIGEST_FUEL and (cities or local_eval.target_cities):
            # Топливный дайджест области подходит для всех трёх городских групп
            cities = SUPPORTED_CITIES

        try:
            interest = float(verdict.get("interest_score", 0.0))
        except (TypeError, ValueError):
            interest = 0.0
        interest = round(max(0.0, min(1.0, interest)), 2)
        if digest_type == DIGEST_OTHER:
            interest = 0.0
        reason = str(verdict.get("reason") or "оценено LLM").strip()[:160]

        return NewsEvaluation(
            is_irkutsk_related=bool(cities),
            is_ad=is_ad,
            interest_score=interest,
            source="llm",
            reason=reason,
            target_cities=cities,
            digest_type=digest_type,
        )

    def _ingest_message_sync(self, message: Message, fallback_ts_ms: int = 0) -> ChannelNewsPost | None:
        if not message.body or not message.body.mid:
            return None
        channel_id = message.recipient.chat_id
        if channel_id is None:
            return None

        raw_text, has_media = extract_channel_message_text(message)
        clean_text = strip_channel_footer(raw_text)
        msg_ts = getattr(message, "timestamp", 0) or fallback_ts_ms
        published_at = (msg_ts / 1000.0) if msg_ts > 0 else time.time()
        simhash_hex = f"{compute_simhash(clean_text):016x}" if clean_text else "0" * 16

        return self.storage.upsert_channel_news_post(
            message_id=message.body.mid,
            channel_id=channel_id,
            published_at=published_at,
            raw_text=raw_text,
            clean_text=clean_text,
            simhash=simhash_hex,
            has_media=has_media,
        )

    async def on_channel_message(
        self,
        bot: Bot,
        message: Message,
        timestamp_ms: int = 0,
        *,
        is_edit: bool = False,
    ) -> None:
        """Принимает новый или отредактированный пост из канала MAX в реальном времени."""
        if not self.is_configured or not self.is_source_channel(message.recipient.chat_id):
            return
        async with self._lock:
            post = self._ingest_message_sync(message, fallback_ts_ms=timestamp_ms)
            if post is None:
                return
            action_logger.info(
                "NEWS_CHANNEL_POST_RECEIVED mid=%s edit=%s media=%s text=%r",
                post.message_id,
                is_edit,
                post.has_media,
                strip_invisible(post.clean_text)[:90],
            )
            if not post.evaluated:
                await self._evaluate_and_save(post)
        await self.run_tick(bot, sync_channel=False)

    def on_channel_message_removed(self, chat_id: int, message_id: str) -> None:
        """Помечает пост удалённым, если админ удалил его в канале-источнике."""
        if self.is_source_channel(chat_id) and message_id:
            self.storage.mark_channel_news_deleted(message_id)
            action_logger.info("NEWS_CHANNEL_POST_DELETED mid=%s", message_id)

    async def _evaluate_and_save(self, post: ChannelNewsPost) -> NewsEvaluation:
        ev = await self.evaluate_post_text(
            post.clean_text,
            post.channel_id,
            raw_text=post.raw_text,
            published_at=post.published_at,
        )
        eligible = ev.is_eligible(self.config.news_min_interest_score)
        self.storage.save_channel_news_evaluation(
            post.message_id,
            is_irkutsk_related=ev.is_irkutsk_related,
            is_ad=ev.is_ad,
            interest_score=ev.interest_score,
            eval_source=ev.source,
            eval_reason=ev.reason,
            eligible=eligible,
            target_cities=ev.target_cities,
            digest_type=ev.digest_type,
        )
        action_logger.info(
            "NEWS_CANDIDATE_EVALUATED mid=%s eligible=%s cities=%s digest=%s ad=%s score=%.2f src=%s reason=%r text=%r",
            post.message_id,
            eligible,
            list(ev.target_cities),
            ev.digest_type,
            ev.is_ad,
            ev.interest_score,
            ev.source,
            ev.reason,
            strip_invisible(post.clean_text)[:80],
        )
        return ev

    async def sync_and_evaluate(
        self,
        bot: Bot,
        *,
        force: bool = False,
        now_ts: float | None = None,
    ) -> int:
        """Подтягивает последние посты из канала MAX через API и оценивает новые кандидаты."""
        channel_id = self.config.news_source_channel_id
        if channel_id is None:
            return 0

        now_mono = time.monotonic()
        if not force and self._last_sync_mono > 0 and (now_mono - self._last_sync_mono) < 90.0:
            return 0

        fetched_count = 0
        try:
            res = await bot.get_messages(chat_id=channel_id, count=30)
            self._last_sync_mono = now_mono
            for m in res.messages or []:
                if self._ingest_message_sync(m) is not None:
                    fetched_count += 1
        except Exception as exc:
            logger.warning("Не удалось синхронизировать посты канала %s: %s", channel_id, exc)

        base_ts = now_ts if now_ts is not None else time.time()
        cutoff_ts = base_ts - max(1, self.config.news_max_age_hours) * 3600.0
        unevaluated = self.storage.list_unevaluated_news_posts(channel_id, min_published_at=cutoff_ts, limit=25)
        for post in unevaluated:
            await self._evaluate_and_save(post)

        return fetched_count

    def _is_duplicate_of_forwarded_for_chat(
        self,
        candidate: ChannelNewsPost,
        target_chat_id: int,
        now_ts: float,
    ) -> bool:
        if not candidate.simhash or candidate.simhash == "0" * 16:
            return False
        cand_int = int(candidate.simhash, 16)
        if cand_int == 0:
            return False
        recent_hashes = self.storage.list_recent_forwarded_simhashes_for_chat(
            candidate.channel_id,
            target_chat_id,
            since_ts=now_ts - 48 * 3600.0,
        )
        for h_hex in recent_hashes:
            if not h_hex:
                continue
            try:
                prev_int = int(h_hex, 16)
            except ValueError:
                continue
            if prev_int != 0 and simhash_distance(cand_int, prev_int) <= 6:
                return True
        return False

    async def _verify_post_exists(self, bot: Bot, message_id: str) -> bool:
        """Перед репостом убеждается, что пост всё ещё существует в канале."""
        try:
            res = await bot.get_messages(message_ids=[message_id])
        except Exception as exc:
            logger.debug("Не удалось перепроверить существование поста %s: %s", message_id, exc)
            return True
        msgs = res.messages or []
        return any(m.body is not None and m.body.mid == message_id for m in msgs)

    async def run_tick(
        self,
        bot: Bot,
        *,
        sync_channel: bool = True,
        force_send: bool = False,
        now_ts: float | None = None,
    ) -> list[ForwardedNewsItem]:
        """Для каждого целевого чата проверяет лимит (0..2/день), расписание и пересылает лучшую новость его города."""
        if not self.is_configured:
            return []

        async with self._lock:
            if not force_send and not self.storage.is_news_enabled():
                return []

            current_ts = now_ts if now_ts is not None else time.time()
            if sync_channel:
                await self.sync_and_evaluate(bot, force=force_send, now_ts=current_ts)

            channel_id = self.config.news_source_channel_id
            if channel_id is None:
                return []

            local_dt = datetime.fromtimestamp(current_ts)

            if self.config.news_daily_limit <= 0:
                return []

            active_slot: tuple[str, float, float, int] | None = None
            max_age_hours = self.config.news_max_age_hours
            if not force_send:
                if self.config.news_daily_limit == 2:
                    active_slot = get_active_news_slot(local_dt, self.config)
                    if active_slot is None:
                        return []
                    max_age_hours = active_slot[3]
                elif not is_within_active_hours(
                    local_dt,
                    self.config.news_active_hours_start,
                    self.config.news_active_hours_end,
                ):
                    return []

            midnight_ts = local_midnight_timestamp(current_ts)
            min_pub = current_ts - max(1, max_age_hours) * 3600.0
            max_pub = (
                current_ts
                if force_send
                else current_ts - max(0, self.config.news_min_post_age_minutes) * 60.0
            )

            delivered_items: list[ForwardedNewsItem] = []
            verified_cache: dict[str, bool] = {}

            for target_chat_id in self.config.news_target_chat_ids:
                city = await self._resolve_target_chat_city(bot, target_chat_id)
                if city is None:
                    logger.warning(
                        "NEWS_CHAT_CITY_UNKNOWN chat_id=%s (задайте NEWS_CHAT_TOPICS или название чата)",
                        target_chat_id,
                    )
                    continue

                # Жёсткий дневной лимит (2/день на чат) действует всегда, включая ручной /news now
                sent_today = self.storage.count_forwarded_since_for_chat(
                    channel_id,
                    target_chat_id,
                    midnight_ts,
                )
                if sent_today >= self.config.news_daily_limit:
                    continue

                if not force_send:
                    if active_slot is not None:
                        _, slot_start, slot_end, _ = active_slot
                        sent_in_slot = self.storage.count_forwarded_between_for_chat(
                            channel_id,
                            target_chat_id,
                            slot_start,
                            slot_end,
                        )
                        if sent_in_slot >= 1:
                            continue
                    else:
                        last_fwd_at, next_fwd_at = self.storage.get_news_chat_schedule_state(target_chat_id)
                        if next_fwd_at is not None and current_ts < next_fwd_at:
                            continue
                        if last_fwd_at is not None and next_fwd_at is None:
                            min_gap = max(
                                60.0,
                                (self.config.news_interval_minutes - self.config.news_interval_jitter_minutes) * 60.0,
                            )
                            if (current_ts - last_fwd_at) < min_gap:
                                continue

                candidates = self.storage.list_eligible_news_candidates_for_chat(
                    channel_id,
                    target_chat_id,
                    city,
                    min_published_at=min_pub,
                    max_published_at=max_pub,
                    min_interest_score=self.config.news_min_interest_score,
                )
                candidates.sort(
                    key=lambda p: (
                        p.interest_score - 0.025 * max(0.0, (current_ts - p.published_at) / 3600.0),
                        p.published_at,
                    ),
                    reverse=True,
                )

                chosen: ChannelNewsPost | None = None
                for cand in candidates:
                    if cand.digest_type == DIGEST_FUEL and self.storage.has_forwarded_digest_since(
                        channel_id,
                        target_chat_id,
                        DIGEST_FUEL,
                        current_ts - 24 * 3600.0,
                    ):
                        continue
                    if self._is_duplicate_of_forwarded_for_chat(cand, target_chat_id, current_ts):
                        if cand.target_cities == (city,) and not cand.forwarded_chat_ids:
                            self.storage.save_channel_news_evaluation(
                                cand.message_id,
                                is_irkutsk_related=cand.is_irkutsk_related,
                                is_ad=cand.is_ad,
                                interest_score=cand.interest_score,
                                eval_source=cand.eval_source,
                                eval_reason="дубликат уже пересланной новости",
                                eligible=False,
                                target_cities=cand.target_cities,
                                digest_type=cand.digest_type,
                            )
                        continue

                    exists = verified_cache.get(cand.message_id)
                    if exists is None:
                        exists = await self._verify_post_exists(bot, cand.message_id)
                        verified_cache[cand.message_id] = exists
                    if not exists:
                        self.storage.mark_channel_news_deleted(cand.message_id)
                        action_logger.info("NEWS_SKIPPED_DELETED mid=%s", cand.message_id)
                        continue

                    chosen = cand
                    break

                if chosen is None:
                    # Нет подходящих новостей для этого города — просто ничего не пересылаем
                    continue

                if delivered_items and now_ts is None:
                    await asyncio.sleep(1.2)

                fwd_link = NewMessageLink(type=MessageLinkType.FORWARD, mid=chosen.message_id)
                try:
                    await bot.send_message(chat_id=target_chat_id, link=fwd_link)
                except Exception as exc:
                    logger.warning(
                        "NEWS_FORWARD_CHAT_FAILED mid=%s city=%s target_chat=%s err=%s",
                        chosen.message_id,
                        city,
                        target_chat_id,
                        exc,
                    )
                    continue

                next_delay = self.compute_next_interval_seconds()
                next_at = current_ts + next_delay
                self.storage.record_news_delivery(chosen.message_id, channel_id, target_chat_id, current_ts)
                self.storage.set_news_chat_schedule_state(target_chat_id, current_ts, next_at)

                updated_post = self.storage.get_channel_news_post(chosen.message_id) or chosen
                delivered_items.append(ForwardedNewsItem(chat_id=target_chat_id, city=city, post=updated_post))
                action_logger.info(
                    "NEWS_FORWARDED mid=%s city=%s target_chat=%s digest=%s score=%.2f next_in_min=%.0f text=%r",
                    chosen.message_id,
                    city,
                    target_chat_id,
                    chosen.digest_type,
                    chosen.interest_score,
                    next_delay / 60.0,
                    strip_invisible(chosen.clean_text)[:90],
                )

            return delivered_items

    @staticmethod
    def _format_post_tags(post: ChannelNewsPost) -> str:
        tags: list[str] = []
        if post.digest_type == DIGEST_FUEL:
            tags.append("топливо")
        elif post.digest_type == DIGEST_EVENING_TRAFFIC:
            tags.append("веч. пробки")
        elif post.digest_type == DIGEST_OTHER:
            tags.append("дайджест ⛔")
        if post.target_cities:
            tags.append("/".join(CITY_LABELS.get(c, c) for c in post.target_cities))
        return f" [{', '.join(tags)}]" if tags else ""

    def format_status_report(self, chat_titles: dict[int, str] | None = None, now_ts: float | None = None) -> str:
        """Форматирует подробную сводку по тематической автопересылке новостей для чата Редакции."""
        if not self.is_configured or self.config.news_source_channel_id is None:
            return (
                "📰 Автопересылка новостей не настроена.\n"
                "Укажите NEWS_SOURCE_CHANNEL_ID и NEWS_TARGET_CHAT_IDS в .env."
            )

        current_ts = now_ts if now_ts is not None else time.time()
        channel_id = self.config.news_source_channel_id
        enabled = self.storage.is_news_enabled()
        midnight_ts = local_midnight_timestamp(current_ts)
        min_pub = current_ts - max(1, self.config.news_max_age_hours) * 3600.0
        titles = chat_titles or {}

        chat_lines: list[str] = []
        for cid in self.config.news_target_chat_ids:
            title = titles.get(cid, f"Чат {cid}")
            city = self.get_chat_city_sync(cid, titles)
            city_lbl = CITY_LABELS.get(city, "не определена") if city else "не определена"
            sent_chat = self.storage.count_forwarded_since_for_chat(channel_id, cid, midnight_ts)
            _, next_at = self.storage.get_news_chat_schedule_state(cid)

            q_cnt = (
                len(
                    self.storage.list_eligible_news_candidates_for_chat(
                        channel_id,
                        cid,
                        city,
                        min_published_at=min_pub,
                        max_published_at=current_ts,
                        min_interest_score=self.config.news_min_interest_score,
                    )
                )
                if city
                else 0
            )
            if not enabled:
                slot_str = "на паузе"
            elif sent_chat >= self.config.news_daily_limit:
                slot_str = "лимит на сегодня выполнен"
            elif next_at is not None and next_at > current_ts:
                rem_min = max(1, int((next_at - current_ts) // 60))
                slot_str = f"после {datetime.fromtimestamp(next_at).strftime('%H:%M')} (~{rem_min} мин)"
            else:
                slot_str = "слот открыт"
            chat_lines.append(
                f"  • {title} [{city_lbl}]: {sent_chat}/{self.config.news_daily_limit} сегодня | "
                f"в очереди: {q_cnt} | {slot_str}"
            )

        recent = self.storage.list_recent_news_posts(channel_id, limit=6)
        lines = [
            "📰 Автопересылка новостей по городам",
            "",
            f"Статус: {'🟢 включена' if enabled else '🔴 выключена (на паузе)'}",
            f"Лимит: до {self.config.news_daily_limit} новостей/день в каждый город",
            f"Время: {self.config.news_active_hours_start:02d}:00–{self.config.news_active_hours_end:02d}:00, "
            f"пауза между постами {self.config.news_interval_minutes}±{self.config.news_interval_jitter_minutes} мин",
            f"Порог интересности: ≥ {self.config.news_min_interest_score:.2f} "
            f"({'DeepSeek + эвристика' if self.is_llm_configured else 'эвристика'})",
            "Дайджесты: только топливные (во все города) и вечерние с пробками (в Иркутск)",
            "",
            "Города сегодня:",
            *chat_lines,
        ]

        if recent:
            lines.append("\nПоследние посты из канала:")
            status_icons = {
                "forwarded": "✅ переслано",
                "eligible": "🟢 в очереди",
                "rejected": "⚪ отклонено",
                "pending": "⏳ оценка",
                "deleted": "🗑️ удалено",
                "failed": "⚠️ ошибка",
            }
            for p in recent:
                st = status_icons.get(p.status, p.status)
                dt_lbl = datetime.fromtimestamp(p.published_at).strftime("%d.%m %H:%M")
                full_snip = strip_invisible(p.clean_text or p.raw_text)
                snip = (full_snip[:52] + "…") if len(full_snip) > 52 else full_snip
                tag_str = self._format_post_tags(p)
                reason = (p.eval_reason or "").strip()
                if len(reason) > 40:
                    reason = reason[:40] + "…"
                reason_txt = f" — {reason}" if reason else ""
                lines.append(f"• [{dt_lbl}] {st}{tag_str} ({p.interest_score:.2f}) «{snip}»{reason_txt}")

        lines.append("\nКоманды: /news on|off | /news sync | /news now")
        return "\n".join(lines)

    def get_summary_badge(
        self,
        now_ts: float | None = None,
        chat_titles: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        """Короткие показатели для главного пульта управления (/panel)."""
        if not self.is_configured or self.config.news_source_channel_id is None:
            return {"configured": False, "enabled": False, "sent_today": 0, "limit": 0, "per_chat": []}
        current_ts = now_ts if now_ts is not None else time.time()
        channel_id = self.config.news_source_channel_id
        enabled = self.storage.is_news_enabled()
        midnight_ts = local_midnight_timestamp(current_ts)

        per_chat: list[tuple[str, int, int]] = []
        total_sent = 0
        for cid in self.config.news_target_chat_ids:
            cnt = self.storage.count_forwarded_since_for_chat(channel_id, cid, midnight_ts)
            total_sent += cnt
            city = self.get_chat_city_sync(cid, chat_titles)
            short_lbl = CITY_LABELS.get(city, str(cid))[:3] if city else str(cid)
            per_chat.append((short_lbl, cnt, self.config.news_daily_limit))

        return {
            "configured": True,
            "enabled": enabled,
            "sent_today": total_sent,
            "limit": self.config.news_daily_limit * len(self.config.news_target_chat_ids),
            "per_chat_limit": self.config.news_daily_limit,
            "per_chat": per_chat,
        }


def format_forwarded_items_summary(
    items: Sequence[ForwardedNewsItem],
    chat_titles: dict[int, str] | None = None,
) -> str:
    """Форматирует сообщение для Редакции о результатах /news now."""
    if not items:
        return "ℹ️ Сейчас нет подходящих непересланных новостей для групп Иркутска, Ангарска или Шелехова."
    titles = chat_titles or {}
    lines = [f"📤 Переслано новостей: {len(items)}"]
    for item in items:
        title = titles.get(item.chat_id, CITY_LABELS.get(item.city, str(item.chat_id)))
        snip = " ".join((item.post.clean_text or item.post.raw_text).split())
        if len(snip) > 100:
            snip = snip[:100] + "…"
        lines.append(f"• {title} (оценка {item.post.interest_score:.2f}): «{snip}»")
    return "\n".join(lines)
