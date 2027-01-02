"""Конфигурация бота и расширенные политики модерации по умолчанию."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "да"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    return int(value.strip())


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    return int(value.strip())


def _parse_float(value: str | None, default: float) -> float:
    if value is None or value.strip() == "":
        return default
    return float(value.strip())


def _parse_int_set(value: str | None) -> frozenset[int]:
    if not value:
        return frozenset()
    result: set[int] = set()
    for part in value.split(","):
        cleaned = part.strip()
        if cleaned:
            result.add(int(cleaned))
    return frozenset(result)


def _parse_int_tuple(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    result: list[int] = []
    seen: set[int] = set()
    for part in value.split(","):
        cleaned = part.strip()
        if cleaned:
            cid = int(cleaned)
            if cid not in seen:
                seen.add(cid)
                result.append(cid)
    return tuple(result)


_TOPIC_ALIASES: dict[str, str] = {
    "irkutsk": "irkutsk",
    "иркутск": "irkutsk",
    "angarsk": "angarsk",
    "ангарск": "angarsk",
    "shelekhov": "shelekhov",
    "шелехов": "shelekhov",
}


def _parse_chat_topics(value: str | None) -> dict[int, str]:
    """Парсит сопоставление NEWS_CHAT_TOPICS вида '-123:irkutsk,-456:angarsk'."""
    if not value:
        return {}
    result: dict[int, str] = {}
    for entry in value.split(","):
        cleaned = entry.strip()
        if not cleaned or ":" not in cleaned:
            continue
        cid_raw, topic_raw = cleaned.split(":", 1)
        cid_str = cid_raw.strip()
        topic = _TOPIC_ALIASES.get(topic_raw.strip().lower())
        if cid_str.lstrip("-").isdigit() and topic is not None:
            result[int(cid_str)] = topic
    return result


@dataclass(slots=True)
class ChatPolicy:
    """Настройки модерации для конкретного чата (chat_id=0 — общие настройки по умолчанию)."""

    chat_id: int
    enabled: bool = True
    block_links: bool = True
    allow_marketplace_links: bool = True
    block_forwards_with_ads: bool = True
    allow_private_ads: bool = True
    ad_strictness: str = "medium"  # low | medium | high
    llm_mode: str = "smart"  # smart | all | off
    llm_confidence: float = 0.75
    flood_max_messages: int = 5
    flood_window_seconds: int = 10
    duplicate_limit: int = 3
    duplicate_window_seconds: int = 60
    fuzzy_dup_ratio: int = 88
    max_caps_ratio: float = 0.75
    max_message_length: int = 4000
    strikes_to_kick: int = 0
    hard_spam_strikes_to_kick: int = 3
    block_on_kick: bool = False
    strike_ttl_hours: int = 24
    warn_in_chat: bool = False
    warn_autodelete_seconds: int = 15
    exempt_admins: bool = True
    # Поведение и кросс-чат
    cross_chat_threshold: int = 2
    cross_chat_window_seconds: int = 900
    sandbox_hours: int = 24
    sandbox_messages: int = 2
    raid_join_threshold: int = 6
    raid_window_seconds: int = 15
    raid_duration_seconds: int = 300
    cas_auto_kick: bool = True
    # Медиа, локальный ML и анти-обход
    enable_ocr: bool = True
    phash_distance: int = 8
    enable_local_ml: bool = True
    ml_block_threshold: float = 0.92
    ml_allow_threshold: float = 0.15
    ml_escalate_threshold: float = 0.65
    enable_unshorten: bool = True
    enable_dnsbl: bool = True


@dataclass(slots=True)
class AppConfig:
    """Глобальная конфигурация приложения."""

    token: str
    api_url: str | None = None
    editorial_chat_id: int | None = None
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.deepseek.com/v1"
    openai_model: str = "deepseek-chat"
    llm_reasoning_effort: str = ""
    llm_timeout_seconds: float = 18.0
    llm_cache_ttl_hours: int = 72
    safe_browsing_api_key: str | None = None
    superadmin_ids: frozenset[int] = field(default_factory=frozenset)
    database_path: Path = Path("data/moderation.db")
    media_backup_dir: Path = Path("data/deleted_media")
    log_file: Path = Path("logs/bot.log")
    actions_log_file: Path = Path("logs/actions.log")
    log_level: str = "INFO"
    weekly_report_enabled: bool = True
    weekly_report_interval_hours: int = 168

    # Автоматический отбор и пересылка новостей из канала MAX в чаты
    news_enabled: bool = True
    news_source_channel_id: int | None = None
    news_target_chat_ids: tuple[int, ...] = ()
    news_chat_topics: dict[int, str] = field(default_factory=dict)
    news_daily_limit: int = 2
    news_interval_minutes: int = 180
    news_interval_jitter_minutes: int = 30
    news_active_hours_start: int = 9
    news_active_hours_end: int = 22
    news_morning_start: int = 9
    news_morning_end: int = 13
    news_evening_start: int = 16
    news_evening_end: int = 21
    news_max_age_hours: int = 8
    news_morning_max_age_hours: int = 12
    news_min_post_age_minutes: int = 3
    news_min_interest_score: float = 0.65
    news_poll_seconds: int = 180

    default_block_links: bool = True
    default_allow_marketplace_links: bool = True
    default_block_forwards_with_ads: bool = True
    default_allow_private_ads: bool = True
    default_ad_strictness: str = "medium"
    default_llm_mode: str = "smart"
    default_llm_confidence: float = 0.75
    default_flood_max_messages: int = 5
    default_flood_window_seconds: int = 10
    default_duplicate_limit: int = 3
    default_duplicate_window_seconds: int = 60
    default_fuzzy_dup_ratio: int = 88
    default_max_caps_ratio: float = 0.75
    default_max_message_length: int = 4000
    default_strikes_to_kick: int = 0
    default_hard_spam_strikes_to_kick: int = 3
    default_block_on_kick: bool = False
    default_strike_ttl_hours: int = 24
    default_warn_in_chat: bool = False
    default_warn_autodelete_seconds: int = 15
    default_exempt_admins: bool = True
    ad_contact: str = ""
    default_cross_chat_threshold: int = 2
    default_cross_chat_window_seconds: int = 900
    default_sandbox_hours: int = 24
    default_sandbox_messages: int = 2
    default_raid_join_threshold: int = 6
    default_raid_window_seconds: int = 15
    default_raid_duration_seconds: int = 300
    default_cas_auto_kick: bool = True
    default_enable_ocr: bool = True
    default_phash_distance: int = 8
    default_enable_local_ml: bool = True
    default_ml_block_threshold: float = 0.92
    default_ml_allow_threshold: float = 0.15
    default_ml_escalate_threshold: float = 0.65
    default_enable_unshorten: bool = True
    default_enable_dnsbl: bool = True

    def make_default_policy(self, chat_id: int) -> ChatPolicy:
        """Создаёт политику чата на основе глобальных значений по умолчанию."""
        return ChatPolicy(
            chat_id=chat_id,
            block_links=self.default_block_links,
            allow_marketplace_links=self.default_allow_marketplace_links,
            block_forwards_with_ads=self.default_block_forwards_with_ads,
            allow_private_ads=self.default_allow_private_ads,
            ad_strictness=self.default_ad_strictness,
            llm_mode=self.default_llm_mode,
            llm_confidence=self.default_llm_confidence,
            flood_max_messages=self.default_flood_max_messages,
            flood_window_seconds=self.default_flood_window_seconds,
            duplicate_limit=self.default_duplicate_limit,
            duplicate_window_seconds=self.default_duplicate_window_seconds,
            fuzzy_dup_ratio=self.default_fuzzy_dup_ratio,
            max_caps_ratio=self.default_max_caps_ratio,
            max_message_length=self.default_max_message_length,
            strikes_to_kick=self.default_strikes_to_kick,
            hard_spam_strikes_to_kick=self.default_hard_spam_strikes_to_kick,
            block_on_kick=self.default_block_on_kick,
            strike_ttl_hours=self.default_strike_ttl_hours,
            warn_in_chat=self.default_warn_in_chat,
            warn_autodelete_seconds=self.default_warn_autodelete_seconds,
            exempt_admins=self.default_exempt_admins,
            cross_chat_threshold=self.default_cross_chat_threshold,
            cross_chat_window_seconds=self.default_cross_chat_window_seconds,
            sandbox_hours=self.default_sandbox_hours,
            sandbox_messages=self.default_sandbox_messages,
            raid_join_threshold=self.default_raid_join_threshold,
            raid_window_seconds=self.default_raid_window_seconds,
            raid_duration_seconds=self.default_raid_duration_seconds,
            cas_auto_kick=self.default_cas_auto_kick,
            enable_ocr=self.default_enable_ocr,
            phash_distance=self.default_phash_distance,
            enable_local_ml=self.default_enable_local_ml,
            ml_block_threshold=self.default_ml_block_threshold,
            ml_allow_threshold=self.default_ml_allow_threshold,
            ml_escalate_threshold=self.default_ml_escalate_threshold,
            enable_unshorten=self.default_enable_unshorten,
            enable_dnsbl=self.default_enable_dnsbl,
        )

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> AppConfig:
        """Загружает конфигурацию из .env и переменных окружения."""
        if env_path is not None:
            load_dotenv(dotenv_path=env_path, override=False)
        else:
            load_dotenv(override=False)

        token = os.getenv("MAX_BOT_TOKEN", "").strip()
        if not token:
            raise ValueError("Не задан MAX_BOT_TOKEN в переменных окружения или .env")

        strictness = os.getenv("DEFAULT_AD_STRICTNESS", "medium").strip().lower()
        if strictness not in {"low", "medium", "high"}:
            strictness = "medium"

        llm_mode = os.getenv("DEFAULT_LLM_MODE", "smart").strip().lower()
        if llm_mode not in {"smart", "all", "off"}:
            llm_mode = "smart"

        api_url = os.getenv("MAX_API_URL", "").strip() or None
        openai_api_key = os.getenv("OPENAI_API_KEY", "").strip() or None
        openai_base_url = (
            os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1").strip().rstrip("/")
        )
        openai_model = os.getenv("OPENAI_MODEL", "deepseek-chat").strip() or "deepseek-chat"
        llm_reasoning_effort = os.getenv("LLM_REASONING_EFFORT", "").strip()
        safe_browsing_api_key = os.getenv("SAFE_BROWSING_API_KEY", "").strip() or None

        return cls(
            token=token,
            api_url=api_url,
            editorial_chat_id=_parse_optional_int(os.getenv("EDITORIAL_CHAT_ID")),
            openai_api_key=openai_api_key,
            openai_base_url=openai_base_url,
            openai_model=openai_model,
            llm_reasoning_effort=llm_reasoning_effort,
            llm_timeout_seconds=_parse_float(os.getenv("LLM_TIMEOUT_SECONDS"), 18.0),
            llm_cache_ttl_hours=_parse_int(os.getenv("DEFAULT_LLM_CACHE_TTL_HOURS"), 72),
            safe_browsing_api_key=safe_browsing_api_key,
            superadmin_ids=_parse_int_set(os.getenv("SUPERADMIN_IDS")),
            database_path=Path(os.getenv("DATABASE_PATH", "data/moderation.db").strip()),
            media_backup_dir=Path(os.getenv("MEDIA_BACKUP_DIR", "data/deleted_media").strip()),
            log_file=Path(os.getenv("LOG_FILE", "logs/bot.log").strip()),
            actions_log_file=Path(os.getenv("ACTIONS_LOG_FILE", "logs/actions.log").strip()),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
            weekly_report_enabled=_parse_bool(os.getenv("WEEKLY_REPORT_ENABLED"), True),
            weekly_report_interval_hours=_parse_int(os.getenv("WEEKLY_REPORT_INTERVAL_HOURS"), 168),
            news_enabled=_parse_bool(os.getenv("NEWS_ENABLED"), True),
            news_source_channel_id=_parse_optional_int(os.getenv("NEWS_SOURCE_CHANNEL_ID")),
            news_target_chat_ids=_parse_int_tuple(os.getenv("NEWS_TARGET_CHAT_IDS")),
            news_chat_topics=_parse_chat_topics(os.getenv("NEWS_CHAT_TOPICS")),
            news_daily_limit=max(0, _parse_int(os.getenv("NEWS_DAILY_LIMIT"), 2)),
            news_interval_minutes=max(1, _parse_int(os.getenv("NEWS_INTERVAL_MINUTES"), 180)),
            news_interval_jitter_minutes=max(0, _parse_int(os.getenv("NEWS_INTERVAL_JITTER_MINUTES"), 30)),
            news_active_hours_start=_parse_int(os.getenv("NEWS_ACTIVE_HOURS_START"), 9),
            news_active_hours_end=_parse_int(os.getenv("NEWS_ACTIVE_HOURS_END"), 22),
            news_morning_start=_parse_int(os.getenv("NEWS_MORNING_START"), 9),
            news_morning_end=_parse_int(os.getenv("NEWS_MORNING_END"), 13),
            news_evening_start=_parse_int(os.getenv("NEWS_EVENING_START"), 16),
            news_evening_end=_parse_int(os.getenv("NEWS_EVENING_END"), 21),
            news_max_age_hours=max(1, _parse_int(os.getenv("NEWS_MAX_AGE_HOURS"), 8)),
            news_morning_max_age_hours=max(1, _parse_int(os.getenv("NEWS_MORNING_MAX_AGE_HOURS"), 12)),
            news_min_post_age_minutes=max(0, _parse_int(os.getenv("NEWS_MIN_POST_AGE_MINUTES"), 3)),
            news_min_interest_score=_parse_float(os.getenv("NEWS_MIN_INTEREST_SCORE"), 0.65),
            news_poll_seconds=max(30, _parse_int(os.getenv("NEWS_POLL_SECONDS"), 180)),
            default_block_links=_parse_bool(os.getenv("DEFAULT_BLOCK_LINKS"), True),
            default_allow_marketplace_links=_parse_bool(
                os.getenv("DEFAULT_ALLOW_MARKETPLACE_LINKS"), True
            ),
            default_block_forwards_with_ads=_parse_bool(
                os.getenv("DEFAULT_BLOCK_FORWARDS_WITH_ADS"), True
            ),
            default_allow_private_ads=_parse_bool(os.getenv("DEFAULT_ALLOW_PRIVATE_ADS"), True),
            default_ad_strictness=strictness,
            default_llm_mode=llm_mode,
            default_llm_confidence=_parse_float(os.getenv("DEFAULT_LLM_CONFIDENCE"), 0.75),
            default_flood_max_messages=_parse_int(os.getenv("DEFAULT_FLOOD_MAX_MESSAGES"), 5),
            default_flood_window_seconds=_parse_int(os.getenv("DEFAULT_FLOOD_WINDOW_SECONDS"), 10),
            default_duplicate_limit=_parse_int(os.getenv("DEFAULT_DUPLICATE_LIMIT"), 3),
            default_duplicate_window_seconds=_parse_int(
                os.getenv("DEFAULT_DUPLICATE_WINDOW_SECONDS"), 60
            ),
            default_fuzzy_dup_ratio=_parse_int(os.getenv("DEFAULT_FUZZY_DUP_RATIO"), 88),
            default_max_caps_ratio=_parse_float(os.getenv("DEFAULT_MAX_CAPS_RATIO"), 0.75),
            default_max_message_length=_parse_int(os.getenv("DEFAULT_MAX_MESSAGE_LENGTH"), 4000),
            default_strikes_to_kick=_parse_int(os.getenv("DEFAULT_STRIKES_TO_KICK"), 0),
            default_hard_spam_strikes_to_kick=_parse_int(os.getenv("DEFAULT_HARD_SPAM_STRIKES_TO_KICK"), 3),
            default_block_on_kick=_parse_bool(os.getenv("DEFAULT_BLOCK_ON_KICK"), False),
            default_strike_ttl_hours=_parse_int(os.getenv("DEFAULT_STRIKE_TTL_HOURS"), 24),
            default_warn_in_chat=_parse_bool(os.getenv("DEFAULT_WARN_IN_CHAT"), False),
            default_warn_autodelete_seconds=_parse_int(
                os.getenv("DEFAULT_WARN_AUTODELETE_SECONDS"), 15
            ),
            default_exempt_admins=_parse_bool(os.getenv("DEFAULT_EXEMPT_ADMINS"), True),
            ad_contact=os.getenv("AD_CONTACT", "").strip(),
            default_cross_chat_threshold=_parse_int(os.getenv("DEFAULT_CROSS_CHAT_THRESHOLD"), 2),
            default_cross_chat_window_seconds=_parse_int(
                os.getenv("DEFAULT_CROSS_CHAT_WINDOW_SECONDS"), 900
            ),
            default_sandbox_hours=_parse_int(os.getenv("DEFAULT_SANDBOX_HOURS"), 24),
            default_sandbox_messages=_parse_int(os.getenv("DEFAULT_SANDBOX_MESSAGES"), 2),
            default_raid_join_threshold=_parse_int(os.getenv("DEFAULT_RAID_JOIN_THRESHOLD"), 6),
            default_raid_window_seconds=_parse_int(os.getenv("DEFAULT_RAID_WINDOW_SECONDS"), 15),
            default_raid_duration_seconds=_parse_int(os.getenv("DEFAULT_RAID_DURATION_SECONDS"), 300),
            default_cas_auto_kick=_parse_bool(os.getenv("DEFAULT_CAS_AUTO_KICK"), True),
            default_enable_ocr=_parse_bool(os.getenv("DEFAULT_ENABLE_OCR"), True),
            default_phash_distance=_parse_int(os.getenv("DEFAULT_PHASH_DISTANCE"), 8),
            default_enable_local_ml=_parse_bool(os.getenv("DEFAULT_ENABLE_LOCAL_ML"), True),
            default_ml_block_threshold=_parse_float(os.getenv("DEFAULT_ML_BLOCK_THRESHOLD"), 0.92),
            default_ml_allow_threshold=_parse_float(os.getenv("DEFAULT_ML_ALLOW_THRESHOLD"), 0.15),
            default_ml_escalate_threshold=_parse_float(os.getenv("DEFAULT_ML_ESCALATE_THRESHOLD"), 0.65),
            default_enable_unshorten=_parse_bool(os.getenv("DEFAULT_ENABLE_UNSHORTEN"), True),
            default_enable_dnsbl=_parse_bool(os.getenv("DEFAULT_ENABLE_DNSBL"), True),
        )
