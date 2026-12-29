"""Хранилище настроек, инцидентов, обратной связи, CAS, pHash-базы, кэша и метрик LLM."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None  # type: ignore[assignment]

from bot.ad_filter import strip_invisible
from bot.config import AppConfig, ChatPolicy
from bot.media_analyzer import hamming_distance_hex


def _json_dumps(obj: Any) -> str:
    if orjson is not None:
        return orjson.dumps(obj).decode("utf-8")
    return json.dumps(obj, ensure_ascii=False)


def _json_loads(raw: str) -> Any:
    if orjson is not None:
        return orjson.loads(raw)
    return json.loads(raw)


@dataclass(slots=True)
class ModerationLogEntry:
    """Запись о срабатывании модерации."""

    created_at: float
    chat_id: int
    user_id: int
    category: str
    rule: str
    reason: str
    action: str


@dataclass(slots=True)
class KnownChat:
    """Модерируемый чат, известный боту."""

    chat_id: int
    title: str
    updated_at: float


@dataclass(slots=True)
class CasBanEntry:
    """Запись в локальной межчатовой базе спамеров (Local CAS)."""

    user_id: int
    reason: str
    added_by: int | None
    source_chat_id: int | None
    created_at: float


@dataclass(slots=True)
class NewcomerRecord:
    """Запись о недавно вступившем участнике (песочница)."""

    chat_id: int
    user_id: int
    joined_at: float
    clean_messages: int


@dataclass(slots=True)
class DeletedIncident:
    """Полная карточка удалённого сообщения для чата редакции."""

    id: int
    created_at: float
    chat_id: int
    chat_title: str
    user_id: int
    user_name: str
    username: str
    original_message_id: str
    text: str
    attachment_texts: str
    markup_urls: tuple[str, ...]
    media_paths: tuple[str, ...]
    image_phashes: tuple[str, ...]
    ocr_text: str
    category: str
    matched_rule: str
    reason: str
    editorial_message_id: str | None
    status: str
    reviewed_by: int | None


@dataclass(slots=True)
class ExemptUserEntry:
    """Разрешённый пользователь/рекламодатель с опциональным сроком и заметкой."""

    chat_id: int
    user_id: int
    note: str
    expires_at: float | None
    added_by: int | None
    created_at: float


@dataclass(slots=True)
class AllowedAdRule:
    """Разрешённая рекламная кампания/фраза с опциональным сроком действия."""

    id: int
    chat_id: int
    pattern: str
    norm_pattern: str
    note: str
    expires_at: float | None
    added_by: int | None
    created_at: float


@dataclass(slots=True)
class FeedbackExample:
    """Обучающий пример от редакции ('allow' или 'block')."""

    id: int
    incident_id: int
    chat_id: int
    label: str  # "allow" | "block"
    text: str
    norm_text: str
    has_image: bool
    rule: str
    reason: str
    reviewer_id: int | None
    created_at: float


@dataclass(slots=True)
class ChannelNewsPost:
    """Пост из канала-источника MAX с оценкой релевантности/интереса, городами и статусом пересылки."""

    message_id: str
    channel_id: int
    published_at: float
    raw_text: str
    clean_text: str
    simhash: str
    has_media: bool
    evaluated: bool
    is_irkutsk_related: bool
    is_ad: bool
    interest_score: float
    eval_source: str
    eval_reason: str
    status: str  # pending | eligible | rejected | forwarded | deleted | failed
    forwarded_at: float | None
    forwarded_chat_ids: tuple[int, ...]
    updated_at: float
    target_cities: tuple[str, ...] = ()
    digest_type: str = "none"  # none | fuel | evening_traffic | other_digest


_POLICY_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("allow_marketplace_links", "INTEGER NOT NULL DEFAULT 1"),
    ("allow_private_ads", "INTEGER NOT NULL DEFAULT 1"),
    ("llm_mode", "TEXT NOT NULL DEFAULT 'smart'"),
    ("llm_confidence", "REAL NOT NULL DEFAULT 0.75"),
    ("fuzzy_dup_ratio", "INTEGER NOT NULL DEFAULT 88"),
    ("cross_chat_threshold", "INTEGER NOT NULL DEFAULT 2"),
    ("cross_chat_window_seconds", "INTEGER NOT NULL DEFAULT 900"),
    ("sandbox_hours", "INTEGER NOT NULL DEFAULT 24"),
    ("sandbox_messages", "INTEGER NOT NULL DEFAULT 2"),
    ("raid_join_threshold", "INTEGER NOT NULL DEFAULT 6"),
    ("raid_window_seconds", "INTEGER NOT NULL DEFAULT 15"),
    ("raid_duration_seconds", "INTEGER NOT NULL DEFAULT 300"),
    ("cas_auto_kick", "INTEGER NOT NULL DEFAULT 1"),
    ("enable_ocr", "INTEGER NOT NULL DEFAULT 1"),
    ("phash_distance", "INTEGER NOT NULL DEFAULT 8"),
    ("enable_local_ml", "INTEGER NOT NULL DEFAULT 1"),
    ("ml_block_threshold", "REAL NOT NULL DEFAULT 0.92"),
    ("ml_allow_threshold", "REAL NOT NULL DEFAULT 0.15"),
    ("ml_escalate_threshold", "REAL NOT NULL DEFAULT 0.65"),
    ("hard_spam_strikes_to_kick", "INTEGER NOT NULL DEFAULT 3"),
    ("enable_unshorten", "INTEGER NOT NULL DEFAULT 1"),
    ("enable_dnsbl", "INTEGER NOT NULL DEFAULT 1"),
)

_STRIKES_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("rule", "TEXT NOT NULL DEFAULT ''"),
)

_INCIDENT_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("image_phashes_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("ocr_text", "TEXT NOT NULL DEFAULT ''"),
)

_EXEMPT_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("note", "TEXT NOT NULL DEFAULT ''"),
    ("expires_at", "REAL"),
    ("added_by", "INTEGER"),
    ("created_at", "REAL NOT NULL DEFAULT 0"),
)

_CHANNEL_NEWS_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("target_cities_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("digest_type", "TEXT NOT NULL DEFAULT 'none'"),
)




@dataclass(slots=True)
class PaidAdCampaign:
    """Кампания оплаченной рекламы (разовый пост, закреп или месячный пакет)."""

    id: int
    created_at: float
    created_by: int | None
    tariff_code: str
    tariff_title: str
    price_rub: int
    text: str
    media_paths: tuple[str, ...]
    target_chat_ids: tuple[int, ...]
    total_posts: int
    posts_sent: int
    pin_hours: int
    pin_count: int
    pins_used: int
    next_publish_at: float | None
    status: str  # active | completed | cancelled
    note: str


@dataclass(slots=True)
class PaidAdPin:
    """Активный или завершённый закреп оплаченной рекламы в конкретном чате."""

    id: int
    campaign_id: int
    chat_id: int
    message_id: str
    pinned_at: float
    unpin_at: float
    unpinned_at: float | None
    status: str  # pinned | unpinned


DEFAULT_GLOBAL_WHITELIST_DOMAINS: tuple[str, ...] = (
    "2gis.ru",
    "yandex.ru",
    "ircity.ru",
    "irk.ru",
    "drom.ru",
    "auto.drom.ru",
    "youtube.com",
    "youtu.be",
    "rutube.ru",
    "vkvideo.ru",
    "consultant.ru",
    "base.garant.ru",
    "gosuslugi.ru",
    "gibdd.ru",
    "mvd.ru",
    "interfax.ru",
    "tass.ru",
    "ria.ru",
    "docs.cntd.ru",
)

AUTO_LEARN_SAFE_RULES: frozenset[str] = frozenset(
    {
        "llm_vision_ad",
        "image_phash_block",
        "forward_ad",
        "ad_heuristic",
        "cas_banlist",
        "cross_chat_spam",
        "competitor_channel",
    }
)

_DOMAIN_RE = re.compile(r"^[a-z0-9а-яё](?:[a-z0-9а-яё.-]*[a-z0-9а-яё])?\.[a-zа-яё]{2,}$")


class ModerationStorage:
    """Потокобезопасное SQLite-хранилище для бота-модератора и самообучения."""

    def __init__(self, db_path: Path, config: AppConfig) -> None:
        self._db_path = db_path
        self._config = config
        self._lock = threading.Lock()
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA temp_store=MEMORY;
                PRAGMA cache_size=-16000;
                PRAGMA busy_timeout=5000;

                CREATE TABLE IF NOT EXISTS chat_policies (
                    chat_id INTEGER PRIMARY KEY,
                    enabled INTEGER NOT NULL,
                    block_links INTEGER NOT NULL,
                    allow_marketplace_links INTEGER NOT NULL DEFAULT 1,
                    block_forwards_with_ads INTEGER NOT NULL,
                    allow_private_ads INTEGER NOT NULL DEFAULT 1,
                    ad_strictness TEXT NOT NULL,
                    llm_mode TEXT NOT NULL DEFAULT 'smart',
                    llm_confidence REAL NOT NULL DEFAULT 0.75,
                    flood_max_messages INTEGER NOT NULL,
                    flood_window_seconds INTEGER NOT NULL,
                    duplicate_limit INTEGER NOT NULL,
                    duplicate_window_seconds INTEGER NOT NULL,
                    fuzzy_dup_ratio INTEGER NOT NULL DEFAULT 88,
                    max_caps_ratio REAL NOT NULL,
                    max_message_length INTEGER NOT NULL,
                    strikes_to_kick INTEGER NOT NULL,
                    block_on_kick INTEGER NOT NULL,
                    strike_ttl_hours INTEGER NOT NULL,
                    warn_in_chat INTEGER NOT NULL,
                    warn_autodelete_seconds INTEGER NOT NULL,
                    exempt_admins INTEGER NOT NULL,
                    cross_chat_threshold INTEGER NOT NULL DEFAULT 2,
                    cross_chat_window_seconds INTEGER NOT NULL DEFAULT 900,
                    sandbox_hours INTEGER NOT NULL DEFAULT 24,
                    sandbox_messages INTEGER NOT NULL DEFAULT 2,
                    raid_join_threshold INTEGER NOT NULL DEFAULT 6,
                    raid_window_seconds INTEGER NOT NULL DEFAULT 15,
                    raid_duration_seconds INTEGER NOT NULL DEFAULT 300,
                    cas_auto_kick INTEGER NOT NULL DEFAULT 1,
                    enable_ocr INTEGER NOT NULL DEFAULT 1,
                    phash_distance INTEGER NOT NULL DEFAULT 8,
                    enable_local_ml INTEGER NOT NULL DEFAULT 1,
                    ml_block_threshold REAL NOT NULL DEFAULT 0.92,
                    ml_allow_threshold REAL NOT NULL DEFAULT 0.15,
                    ml_escalate_threshold REAL NOT NULL DEFAULT 0.65,
                    hard_spam_strikes_to_kick INTEGER NOT NULL DEFAULT 3,
                    enable_unshorten INTEGER NOT NULL DEFAULT 1,
                    enable_dnsbl INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS known_chats (
                    chat_id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS banwords (
                    chat_id INTEGER NOT NULL,
                    word TEXT NOT NULL,
                    PRIMARY KEY (chat_id, word)
                );

                CREATE TABLE IF NOT EXISTS whitelist_domains (
                    chat_id INTEGER NOT NULL,
                    domain TEXT NOT NULL,
                    PRIMARY KEY (chat_id, domain)
                );

                CREATE TABLE IF NOT EXISTS exempt_users (
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    expires_at REAL,
                    added_by INTEGER,
                    created_at REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (chat_id, user_id)
                );

                CREATE TABLE IF NOT EXISTS allowed_ad_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    pattern TEXT NOT NULL,
                    norm_pattern TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    expires_at REAL,
                    added_by INTEGER,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_allowed_ad_chat
                    ON allowed_ad_rules(chat_id, expires_at);

                CREATE TABLE IF NOT EXISTS shared_banlist (
                    user_id INTEGER PRIMARY KEY,
                    reason TEXT NOT NULL,
                    added_by INTEGER,
                    source_chat_id INTEGER,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS newcomers (
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    joined_at REAL NOT NULL,
                    clean_messages INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (chat_id, user_id)
                );

                CREATE TABLE IF NOT EXISTS image_hashes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    phash TEXT NOT NULL,
                    label TEXT NOT NULL,
                    incident_id INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(incident_id, phash)
                );
                CREATE INDEX IF NOT EXISTS idx_image_hashes_label
                    ON image_hashes(label, id);

                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    verdict_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_llm_cache_ts
                    ON llm_cache(created_at);

                CREATE TABLE IF NOT EXISTS llm_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    chat_id INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    is_violation INTEGER NOT NULL,
                    has_image INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_llm_metrics_ts
                    ON llm_metrics(created_at);

                CREATE TABLE IF NOT EXISTS strikes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    reason TEXT NOT NULL,
                    rule TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_strikes_chat_user_ts
                    ON strikes(chat_id, user_id, created_at);

                CREATE TABLE IF NOT EXISTS moderation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    rule TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    action TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_logs_chat_ts
                    ON moderation_logs(chat_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_logs_ts
                    ON moderation_logs(created_at, category, rule, action);

                CREATE TABLE IF NOT EXISTS deleted_incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    chat_id INTEGER NOT NULL,
                    chat_title TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    user_name TEXT NOT NULL,
                    username TEXT NOT NULL,
                    original_message_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    attachment_texts TEXT NOT NULL,
                    markup_urls_json TEXT NOT NULL,
                    media_paths_json TEXT NOT NULL,
                    image_phashes_json TEXT NOT NULL DEFAULT '[]',
                    ocr_text TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL,
                    matched_rule TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    editorial_message_id TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    reviewed_by INTEGER
                );

                CREATE TABLE IF NOT EXISTS feedback_examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    incident_id INTEGER NOT NULL UNIQUE,
                    chat_id INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    text TEXT NOT NULL,
                    norm_text TEXT NOT NULL,
                    has_image INTEGER NOT NULL,
                    rule TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    reviewer_id INTEGER,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_norm_text
                    ON feedback_examples(label, norm_text);
                CREATE INDEX IF NOT EXISTS idx_feedback_norm_only
                    ON feedback_examples(norm_text, id DESC);
                CREATE INDEX IF NOT EXISTS idx_feedback_ts
                    ON feedback_examples(created_at, label, rule);

                CREATE TABLE IF NOT EXISTS bot_kv_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS channel_news_posts (
                    message_id TEXT PRIMARY KEY,
                    channel_id INTEGER NOT NULL,
                    published_at REAL NOT NULL,
                    raw_text TEXT NOT NULL,
                    clean_text TEXT NOT NULL,
                    simhash TEXT NOT NULL DEFAULT '0000000000000000',
                    has_media INTEGER NOT NULL DEFAULT 0,
                    evaluated INTEGER NOT NULL DEFAULT 0,
                    is_irkutsk_related INTEGER NOT NULL DEFAULT 0,
                    is_ad INTEGER NOT NULL DEFAULT 0,
                    interest_score REAL NOT NULL DEFAULT 0.0,
                    eval_source TEXT NOT NULL DEFAULT '',
                    eval_reason TEXT NOT NULL DEFAULT '',
                    target_cities_json TEXT NOT NULL DEFAULT '[]',
                    digest_type TEXT NOT NULL DEFAULT 'none',
                    status TEXT NOT NULL DEFAULT 'pending',
                    forwarded_at REAL,
                    forwarded_chats_json TEXT NOT NULL DEFAULT '[]',
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_channel_news_status_pub
                    ON channel_news_posts(channel_id, status, published_at DESC);
                CREATE INDEX IF NOT EXISTS idx_channel_news_fwd_at
                    ON channel_news_posts(channel_id, forwarded_at);

                CREATE TABLE IF NOT EXISTS channel_news_deliveries (
                    message_id TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    target_chat_id INTEGER NOT NULL,
                    forwarded_at REAL NOT NULL,
                    PRIMARY KEY (message_id, target_chat_id)
                );
                CREATE INDEX IF NOT EXISTS idx_channel_news_deliv_chat_ts
                    ON channel_news_deliveries(channel_id, target_chat_id, forwarded_at);

                CREATE TABLE IF NOT EXISTS news_engagement (
                    delivery_rowid INTEGER NOT NULL,
                    target_chat_id INTEGER NOT NULL,
                    message_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_news_eng_chat_ts
                    ON news_engagement(target_chat_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_news_eng_msg_chat
                    ON news_engagement(message_id, target_chat_id);

                CREATE TABLE IF NOT EXISTS paid_ad_campaigns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    created_by INTEGER,
                    tariff_code TEXT NOT NULL,
                    tariff_title TEXT NOT NULL,
                    price_rub INTEGER NOT NULL,
                    text TEXT NOT NULL DEFAULT '',
                    media_paths_json TEXT NOT NULL DEFAULT '[]',
                    target_chat_ids_json TEXT NOT NULL DEFAULT '[]',
                    total_posts INTEGER NOT NULL DEFAULT 1,
                    posts_sent INTEGER NOT NULL DEFAULT 0,
                    pin_hours INTEGER NOT NULL DEFAULT 0,
                    pin_count INTEGER NOT NULL DEFAULT 0,
                    pins_used INTEGER NOT NULL DEFAULT 0,
                    next_publish_at REAL,
                    status TEXT NOT NULL DEFAULT 'active',
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_paid_ads_status_next
                    ON paid_ad_campaigns(status, next_publish_at);

                CREATE TABLE IF NOT EXISTS paid_ad_pins (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    campaign_id INTEGER NOT NULL,
                    chat_id INTEGER NOT NULL,
                    message_id TEXT NOT NULL,
                    pinned_at REAL NOT NULL,
                    unpin_at REAL NOT NULL,
                    unpinned_at REAL,
                    status TEXT NOT NULL DEFAULT 'pinned'
                );
                CREATE INDEX IF NOT EXISTS idx_paid_pins_status_unpin
                    ON paid_ad_pins(status, unpin_at);
                """
            )
            self._migrate_table("chat_policies", _POLICY_MIGRATIONS)
            self._migrate_table("strikes", _STRIKES_MIGRATIONS)
            self._migrate_table("deleted_incidents", _INCIDENT_MIGRATIONS)
            self._migrate_table("exempt_users", _EXEMPT_MIGRATIONS)
            self._migrate_table("channel_news_posts", _CHANNEL_NEWS_MIGRATIONS)
            self._backfill_news_deliveries_and_routing()
            self._seed_default_global_whitelist()

    def _migrate_table(self, table: str, migrations: tuple[tuple[str, str], ...]) -> None:
        if table not in {"chat_policies", "strikes", "deleted_incidents", "exempt_users", "channel_news_posts"}:
            raise ValueError(f"Unsupported migration table: {table}")
        cols = {
            row["name"]
            for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()  # nosec B608
        }
        for col_name, col_def in migrations:
            if col_name not in cols:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")  # nosec B608

    def _backfill_news_deliveries_and_routing(self) -> None:
        """Однократно переносит старые доставки новостей в channel_news_deliveries и пересчитывает очередь."""
        rows = self._conn.execute(
            """
            SELECT message_id, channel_id, forwarded_at, forwarded_chats_json
            FROM channel_news_posts
            WHERE status = 'forwarded' AND forwarded_at IS NOT NULL
            """
        ).fetchall()
        for r in rows:
            raw_chats = _json_loads(r["forwarded_chats_json"]) if r["forwarded_chats_json"] else []
            for cid in raw_chats:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO channel_news_deliveries
                        (message_id, channel_id, target_chat_id, forwarded_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (str(r["message_id"]), int(r["channel_id"]), int(cid), float(r["forwarded_at"])),
                )

        migrated = self._conn.execute(
            "SELECT value FROM bot_kv_settings WHERE key = 'news_city_routing_migrated_v1'"
        ).fetchone()
        if migrated is None:
            now = time.time()
            # Сбросим старые непересланные оценки, чтобы посты пересчитались с учётом городов и дайджестов
            self._conn.execute(
                """
                UPDATE channel_news_posts
                SET evaluated = 0,
                    status = 'pending',
                    target_cities_json = '[]',
                    digest_type = 'none',
                    updated_at = ?
                WHERE status = 'eligible'
                   OR (status = 'rejected' AND published_at >= ? AND clean_text != '')
                """,
                (now, now - 48 * 3600.0),
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO bot_kv_settings (key, value, updated_at)
                VALUES ('news_city_routing_migrated_v1', '1', ?)
                """,
                (now,),
            )


    def _seed_default_global_whitelist(self) -> None:
        key = "global_whitelist_seeded_v1"
        row = self._conn.execute(
            "SELECT value FROM bot_kv_settings WHERE key = ?",
            (key,),
        ).fetchone()
        if row is not None:
            return
        for dom in DEFAULT_GLOBAL_WHITELIST_DOMAINS:
            self._conn.execute(
                "INSERT OR IGNORE INTO whitelist_domains (chat_id, domain) VALUES (0, ?)",
                (dom,),
            )
        self._conn.execute(
            """
            INSERT INTO bot_kv_settings (key, value, updated_at)
            VALUES (?, '1', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, time.time()),
        )

    def backup_database(
        self,
        backup_dir: Path | None = None,
        *,
        keep_last: int = 7,
    ) -> Path | None:
        """Создаёт консистентный бэкап SQLite с очисткой WAL и хранит последние keep_last копий."""
        if str(self._db_path) == ":memory:":
            return None
        target_dir = backup_dir or (self._db_path.parent / "backups")
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = target_dir / f"moderation_{stamp}.db"
        with self._lock:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            dst_conn = sqlite3.connect(str(dest))
            try:
                self._conn.backup(dst_conn)
            finally:
                dst_conn.close()
        backups = sorted(
            target_dir.glob("moderation_*.db"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old_file in backups[max(1, keep_last) :]:
            try:
                old_file.unlink()
            except OSError:
                continue
        return dest

    def auto_confirm_pending_incidents(
        self,
        *,
        min_age_hours: float = 48.0,
        safe_rules: frozenset[str] = AUTO_LEARN_SAFE_RULES,
        limit: int = 100,
    ) -> int:
        """Автоматически подтверждает старые pending-инциденты по высокоточным правилам для дообучения ML."""
        if not safe_rules or limit <= 0:
            return 0
        cutoff = time.time() - max(1.0, min_age_hours) * 3600.0
        rules_list = sorted(safe_rules)
        placeholders = ",".join("?" for _ in rules_list)
        confirmed = 0
        now = time.time()
        with self._lock, self._conn:
            rows = self._conn.execute(
                f"""
                SELECT * FROM deleted_incidents
                WHERE status = 'pending'
                  AND created_at <= ?
                  AND matched_rule IN ({placeholders})
                ORDER BY id ASC
                LIMIT ?
                """,  # nosec B608
                (cutoff, *rules_list, int(limit)),
            ).fetchall()
            for r in rows:
                inc_id = int(r["id"])
                cur = self._conn.execute(
                    """
                    UPDATE deleted_incidents
                    SET status = 'auto_confirmed', reviewed_by = 0
                    WHERE id = ? AND status = 'pending'
                    """,
                    (inc_id,),
                )
                if cur.rowcount == 0:
                    continue
                confirmed += 1
                combined_text = " ".join(
                    p
                    for p in (
                        str(r["text"] or "").strip(),
                        str(r["attachment_texts"] or "").strip(),
                        str(r["ocr_text"] or "").strip(),
                    )
                    if p
                ).strip()
                norm_text = " ".join(str(r["text"] or "").lower().split())
                if combined_text:
                    phashes_raw = str(r["image_phashes_json"] or "[]")
                    has_image = bool(
                        str(r["media_paths_json"] or "[]") not in {"", "[]"}
                        or phashes_raw not in {"", "[]"}
                    )
                    self._conn.execute(
                        """
                        INSERT INTO feedback_examples (
                            incident_id, chat_id, label, text, norm_text, has_image,
                            rule, reason, reviewer_id, created_at
                        ) VALUES (?, ?, 'block', ?, ?, ?, ?, ?, 0, ?)
                        ON CONFLICT(incident_id) DO NOTHING
                        """,
                        (
                            inc_id,
                            int(r["chat_id"]),
                            combined_text,
                            norm_text,
                            int(has_image),
                            str(r["matched_rule"]),
                            str(r["reason"]),
                            now,
                        ),
                    )
                try:
                    phashes = _json_loads(str(r["image_phashes_json"] or "[]"))
                except Exception:
                    phashes = []
                if isinstance(phashes, list):
                    for ph in phashes:
                        clean_ph = str(ph).strip().lower()
                        if len(clean_ph) == 16:
                            self._conn.execute(
                                """
                                INSERT INTO image_hashes (incident_id, phash, label, created_at)
                                VALUES (?, ?, 'block', ?)
                                ON CONFLICT(incident_id, phash) DO NOTHING
                                """,
                                (inc_id, clean_ph, now),
                            )
        return confirmed

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def prune_old_data(
        self,
        *,
        cache_ttl_hours: int = 72,
        retention_days: int = 90,
        media_backup_dir: Path | None = None,
        media_retention_days: int = 30,
    ) -> dict[str, int]:
        """Удаляет просроченный кэш LLM, старые метрики/логи и устаревшие резервные фото."""
        now = time.time()
        cache_cutoff = now - max(1, cache_ttl_hours) * 3600
        data_cutoff = now - max(1, retention_days) * 86400
        media_cutoff = now - max(1, media_retention_days) * 86400

        with self._lock, self._conn:
            c1 = self._conn.execute("DELETE FROM llm_cache WHERE created_at < ?", (cache_cutoff,)).rowcount
            c2 = self._conn.execute("DELETE FROM llm_metrics WHERE created_at < ?", (data_cutoff,)).rowcount
            c3 = self._conn.execute("DELETE FROM moderation_logs WHERE created_at < ?", (data_cutoff,)).rowcount
            c4 = self._conn.execute("DELETE FROM strikes WHERE created_at < ?", (data_cutoff,)).rowcount
            self._conn.execute(
                "DELETE FROM channel_news_posts WHERE published_at < ?",
                (data_cutoff,),
            )
            self._conn.execute(
                "DELETE FROM channel_news_deliveries WHERE forwarded_at < ?",
                (data_cutoff,),
            )
            self._conn.execute(
                "DELETE FROM exempt_users WHERE expires_at IS NOT NULL AND expires_at < ?",
                (now,),
            )
            self._conn.execute(
                "DELETE FROM allowed_ad_rules WHERE expires_at IS NOT NULL AND expires_at < ?",
                (now,),
            )
            self._conn.execute("PRAGMA optimize")

        files_removed = 0
        if media_backup_dir is not None and media_backup_dir.is_dir():
            for entry in media_backup_dir.iterdir():
                if entry.is_file():
                    try:
                        if entry.stat().st_mtime < media_cutoff:
                            entry.unlink()
                            files_removed += 1
                    except OSError:
                        continue

        return {
            "llm_cache": int(c1 or 0),
            "llm_metrics": int(c2 or 0),
            "moderation_logs": int(c3 or 0),
            "strikes": int(c4 or 0),
            "media_files": files_removed,
        }

    # --- Известные модерируемые чаты ---

    def upsert_known_chat(self, chat_id: int, title: str) -> None:
        now = time.time()
        clean_title = title.strip() or f"Чат {chat_id}"
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO known_chats (chat_id, title, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    title = excluded.title,
                    updated_at = excluded.updated_at
                """,
                (chat_id, clean_title, now),
            )

    def remove_known_chat(self, chat_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM known_chats WHERE chat_id = ?", (chat_id,))

    def list_known_chats(self) -> list[KnownChat]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT chat_id, title, updated_at FROM known_chats ORDER BY updated_at DESC"
            ).fetchall()
        return [
            KnownChat(
                chat_id=int(r["chat_id"]),
                title=str(r["title"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    # --- Политики чатов ---

    def _row_to_policy(self, row: sqlite3.Row, chat_id: int) -> ChatPolicy:
        return ChatPolicy(
            chat_id=chat_id,
            enabled=bool(row["enabled"]),
            block_links=bool(row["block_links"]),
            allow_marketplace_links=bool(row["allow_marketplace_links"]),
            block_forwards_with_ads=bool(row["block_forwards_with_ads"]),
            allow_private_ads=bool(row["allow_private_ads"]),
            ad_strictness=row["ad_strictness"],
            llm_mode=row["llm_mode"],
            llm_confidence=float(row["llm_confidence"]),
            flood_max_messages=row["flood_max_messages"],
            flood_window_seconds=row["flood_window_seconds"],
            duplicate_limit=row["duplicate_limit"],
            duplicate_window_seconds=row["duplicate_window_seconds"],
            fuzzy_dup_ratio=int(row["fuzzy_dup_ratio"]),
            max_caps_ratio=row["max_caps_ratio"],
            max_message_length=row["max_message_length"],
            strikes_to_kick=row["strikes_to_kick"],
            hard_spam_strikes_to_kick=int(row["hard_spam_strikes_to_kick"]),
            block_on_kick=bool(row["block_on_kick"]),
            strike_ttl_hours=row["strike_ttl_hours"],
            warn_in_chat=bool(row["warn_in_chat"]),
            warn_autodelete_seconds=row["warn_autodelete_seconds"],
            exempt_admins=bool(row["exempt_admins"]),
            cross_chat_threshold=int(row["cross_chat_threshold"]),
            cross_chat_window_seconds=int(row["cross_chat_window_seconds"]),
            sandbox_hours=int(row["sandbox_hours"]),
            sandbox_messages=int(row["sandbox_messages"]),
            raid_join_threshold=int(row["raid_join_threshold"]),
            raid_window_seconds=int(row["raid_window_seconds"]),
            raid_duration_seconds=int(row["raid_duration_seconds"]),
            cas_auto_kick=bool(row["cas_auto_kick"]),
            enable_ocr=bool(row["enable_ocr"]),
            phash_distance=int(row["phash_distance"]),
            enable_local_ml=bool(row["enable_local_ml"]),
            ml_block_threshold=float(row["ml_block_threshold"]),
            ml_allow_threshold=float(row["ml_allow_threshold"]),
            ml_escalate_threshold=float(row["ml_escalate_threshold"]),
            enable_unshorten=bool(row["enable_unshorten"]),
            enable_dnsbl=bool(row["enable_dnsbl"]),
        )

    def get_policy(self, chat_id: int) -> ChatPolicy:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chat_policies WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if row is None and chat_id != 0:
                row = self._conn.execute(
                    "SELECT * FROM chat_policies WHERE chat_id = 0"
                ).fetchone()
        if row is None:
            return self._config.make_default_policy(chat_id)
        return self._row_to_policy(row, chat_id)

    def save_policy(self, policy: ChatPolicy) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO chat_policies (
                    chat_id, enabled, block_links, allow_marketplace_links, block_forwards_with_ads, allow_private_ads,
                    ad_strictness, llm_mode, llm_confidence,
                    flood_max_messages, flood_window_seconds, duplicate_limit,
                    duplicate_window_seconds, fuzzy_dup_ratio, max_caps_ratio, max_message_length,
                    strikes_to_kick, hard_spam_strikes_to_kick, block_on_kick, strike_ttl_hours,
                    warn_in_chat, warn_autodelete_seconds, exempt_admins,
                    cross_chat_threshold, cross_chat_window_seconds, sandbox_hours, sandbox_messages,
                    raid_join_threshold, raid_window_seconds, raid_duration_seconds, cas_auto_kick,
                    enable_ocr, phash_distance, enable_local_ml, ml_block_threshold, ml_allow_threshold,
                    ml_escalate_threshold, enable_unshorten, enable_dnsbl
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    enabled = excluded.enabled,
                    block_links = excluded.block_links,
                    allow_marketplace_links = excluded.allow_marketplace_links,
                    block_forwards_with_ads = excluded.block_forwards_with_ads,
                    allow_private_ads = excluded.allow_private_ads,
                    ad_strictness = excluded.ad_strictness,
                    llm_mode = excluded.llm_mode,
                    llm_confidence = excluded.llm_confidence,
                    flood_max_messages = excluded.flood_max_messages,
                    flood_window_seconds = excluded.flood_window_seconds,
                    duplicate_limit = excluded.duplicate_limit,
                    duplicate_window_seconds = excluded.duplicate_window_seconds,
                    fuzzy_dup_ratio = excluded.fuzzy_dup_ratio,
                    max_caps_ratio = excluded.max_caps_ratio,
                    max_message_length = excluded.max_message_length,
                    strikes_to_kick = excluded.strikes_to_kick,
                    hard_spam_strikes_to_kick = excluded.hard_spam_strikes_to_kick,
                    block_on_kick = excluded.block_on_kick,
                    strike_ttl_hours = excluded.strike_ttl_hours,
                    warn_in_chat = excluded.warn_in_chat,
                    warn_autodelete_seconds = excluded.warn_autodelete_seconds,
                    exempt_admins = excluded.exempt_admins,
                    cross_chat_threshold = excluded.cross_chat_threshold,
                    cross_chat_window_seconds = excluded.cross_chat_window_seconds,
                    sandbox_hours = excluded.sandbox_hours,
                    sandbox_messages = excluded.sandbox_messages,
                    raid_join_threshold = excluded.raid_join_threshold,
                    raid_window_seconds = excluded.raid_window_seconds,
                    raid_duration_seconds = excluded.raid_duration_seconds,
                    cas_auto_kick = excluded.cas_auto_kick,
                    enable_ocr = excluded.enable_ocr,
                    phash_distance = excluded.phash_distance,
                    enable_local_ml = excluded.enable_local_ml,
                    ml_block_threshold = excluded.ml_block_threshold,
                    ml_allow_threshold = excluded.ml_allow_threshold,
                    ml_escalate_threshold = excluded.ml_escalate_threshold,
                    enable_unshorten = excluded.enable_unshorten,
                    enable_dnsbl = excluded.enable_dnsbl
                """,
                (
                    policy.chat_id,
                    int(policy.enabled),
                    int(policy.block_links),
                    int(policy.allow_marketplace_links),
                    int(policy.block_forwards_with_ads),
                    int(policy.allow_private_ads),
                    policy.ad_strictness,
                    policy.llm_mode,
                    policy.llm_confidence,
                    policy.flood_max_messages,
                    policy.flood_window_seconds,
                    policy.duplicate_limit,
                    policy.duplicate_window_seconds,
                    policy.fuzzy_dup_ratio,
                    policy.max_caps_ratio,
                    policy.max_message_length,
                    policy.strikes_to_kick,
                    policy.hard_spam_strikes_to_kick,
                    int(policy.block_on_kick),
                    policy.strike_ttl_hours,
                    int(policy.warn_in_chat),
                    policy.warn_autodelete_seconds,
                    int(policy.exempt_admins),
                    policy.cross_chat_threshold,
                    policy.cross_chat_window_seconds,
                    policy.sandbox_hours,
                    policy.sandbox_messages,
                    policy.raid_join_threshold,
                    policy.raid_window_seconds,
                    policy.raid_duration_seconds,
                    int(policy.cas_auto_kick),
                    int(policy.enable_ocr),
                    policy.phash_distance,
                    int(policy.enable_local_ml),
                    policy.ml_block_threshold,
                    policy.ml_allow_threshold,
                    policy.ml_escalate_threshold,
                    int(policy.enable_unshorten),
                    int(policy.enable_dnsbl),
                ),
            )

    def list_all_policy_chat_ids(self) -> list[int]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT chat_id FROM chat_policies
                UNION
                SELECT chat_id FROM known_chats
                """
            ).fetchall()
        ids = {0}
        for r in rows:
            ids.add(int(r["chat_id"]))
        return sorted(ids)

    # --- Стоп-слова, белый список доменов, исключения ---

    def add_banword(self, chat_id: int, word: str) -> bool:
        cleaned = word.strip().lower()
        if not cleaned:
            return False
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO banwords (chat_id, word) VALUES (?, ?)",
                (chat_id, cleaned),
            )
            return cur.rowcount > 0

    def remove_banword(self, chat_id: int, word: str) -> bool:
        cleaned = word.strip().lower()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM banwords WHERE chat_id IN (0, ?) AND word = ?",
                (chat_id, cleaned),
            )
            return cur.rowcount > 0

    def list_banwords(self, chat_id: int) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT word FROM banwords WHERE chat_id IN (0, ?) ORDER BY word",
                (chat_id,),
            ).fetchall()
        return [str(r["word"]) for r in rows]

    def add_whitelist_domain(self, chat_id: int, domain: str) -> bool:
        cleaned = domain.strip().lower().lstrip(".")
        if cleaned.startswith("www."):
            cleaned = cleaned[4:]
        if (
            not cleaned
            or len(cleaned) > 253
            or ".." in cleaned
            or "." not in cleaned
            or any(ch.isspace() for ch in cleaned)
            or not _DOMAIN_RE.match(cleaned)
        ):
            return False
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO whitelist_domains (chat_id, domain) VALUES (?, ?)",
                (chat_id, cleaned),
            )
            return cur.rowcount > 0

    def remove_whitelist_domain(self, chat_id: int, domain: str) -> bool:
        cleaned = domain.strip().lower().lstrip(".")
        if cleaned.startswith("www."):
            cleaned = cleaned[4:]
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM whitelist_domains WHERE chat_id IN (0, ?) AND domain = ?",
                (chat_id, cleaned),
            )
            return cur.rowcount > 0

    def list_whitelist_domains(self, chat_id: int) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT domain FROM whitelist_domains WHERE chat_id IN (0, ?) ORDER BY domain",
                (chat_id,),
            ).fetchall()
        return [str(r["domain"]) for r in rows]

    def add_exempt_user(
        self,
        chat_id: int,
        user_id: int,
        *,
        note: str = "",
        days: float = 0.0,
        added_by: int | None = None,
    ) -> bool:
        now = time.time()
        expires_at = (now + days * 86400.0) if days > 0 else None
        clean_note = note.strip()[:200]
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO exempt_users (chat_id, user_id, note, expires_at, added_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chat_id, user_id) DO UPDATE SET
                    note = CASE WHEN excluded.note != '' THEN excluded.note ELSE exempt_users.note END,
                    expires_at = excluded.expires_at,
                    added_by = excluded.added_by,
                    created_at = excluded.created_at
                """,
                (chat_id, user_id, clean_note, expires_at, added_by, now),
            )
            return cur.rowcount > 0

    def remove_exempt_user(self, chat_id: int, user_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM exempt_users WHERE chat_id IN (0, ?) AND user_id = ?",
                (chat_id, user_id),
            )
            return cur.rowcount > 0

    def is_exempt_user(self, chat_id: int, user_id: int) -> bool:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM exempt_users
                WHERE chat_id IN (0, ?)
                  AND user_id = ?
                  AND (expires_at IS NULL OR expires_at > ?)
                LIMIT 1
                """,
                (chat_id, user_id, now),
            ).fetchone()
        return row is not None

    def list_exempt_users(self, chat_id: int | None = None, limit: int = 30) -> list[ExemptUserEntry]:
        now = time.time()
        with self._lock:
            if chat_id is None or chat_id == 0:
                rows = self._conn.execute(
                    """
                    SELECT chat_id, user_id, note, expires_at, added_by, created_at
                    FROM exempt_users
                    WHERE expires_at IS NULL OR expires_at > ?
                    ORDER BY created_at DESC, user_id DESC
                    LIMIT ?
                    """,
                    (now, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT chat_id, user_id, note, expires_at, added_by, created_at
                    FROM exempt_users
                    WHERE chat_id IN (0, ?)
                      AND (expires_at IS NULL OR expires_at > ?)
                    ORDER BY created_at DESC, user_id DESC
                    LIMIT ?
                    """,
                    (chat_id, now, limit),
                ).fetchall()
        return [
            ExemptUserEntry(
                chat_id=int(r["chat_id"]),
                user_id=int(r["user_id"]),
                note=str(r["note"] or ""),
                expires_at=float(r["expires_at"]) if r["expires_at"] is not None else None,
                added_by=r["added_by"],
                created_at=float(r["created_at"] or 0.0),
            )
            for r in rows
        ]

    # --- Разрешённые рекламные кампании / тексты ---

    def add_allowed_ad_rule(
        self,
        chat_id: int,
        pattern: str,
        *,
        note: str = "",
        days: float = 0.0,
        added_by: int | None = None,
    ) -> int:
        now = time.time()
        clean_pattern = pattern.strip()[:600]
        norm = strip_invisible(clean_pattern).lower()
        if not norm:
            raise ValueError("Пустой текст/фраза для разрешённой рекламы")
        expires_at = (now + days * 86400.0) if days > 0 else None
        clean_note = note.strip()[:200]
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO allowed_ad_rules (chat_id, pattern, norm_pattern, note, expires_at, added_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (chat_id, clean_pattern, norm, clean_note, expires_at, added_by, now),
            )
            return int(cur.lastrowid or 0)

    def remove_allowed_ad_rule(self, rule_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM allowed_ad_rules WHERE id = ?", (rule_id,))
            return cur.rowcount > 0

    def list_allowed_ad_rules(self, chat_id: int | None = None, limit: int = 30) -> list[AllowedAdRule]:
        now = time.time()
        with self._lock:
            if chat_id is None or chat_id == 0:
                rows = self._conn.execute(
                    """
                    SELECT * FROM allowed_ad_rules
                    WHERE expires_at IS NULL OR expires_at > ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (now, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM allowed_ad_rules
                    WHERE chat_id IN (0, ?)
                      AND (expires_at IS NULL OR expires_at > ?)
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (chat_id, now, limit),
                ).fetchall()
        return [
            AllowedAdRule(
                id=int(r["id"]),
                chat_id=int(r["chat_id"]),
                pattern=str(r["pattern"]),
                norm_pattern=str(r["norm_pattern"]),
                note=str(r["note"] or ""),
                expires_at=float(r["expires_at"]) if r["expires_at"] is not None else None,
                added_by=r["added_by"],
                created_at=float(r["created_at"] or 0.0),
            )
            for r in rows
        ]

    def matches_allowed_ad(self, chat_id: int, text: str) -> bool:
        norm_text = strip_invisible(text).lower()
        if not norm_text:
            return False
        rules = self.list_allowed_ad_rules(chat_id=chat_id, limit=100)
        for rule in rules:
            pat = rule.norm_pattern
            if not pat:
                continue
            if len(pat) >= 3 and pat in norm_text:
                return True
            if len(pat) >= 30 and fuzz.token_set_ratio(pat, norm_text) >= 86:
                return True
        return False

    # --- Локальный CAS ---

    def add_cas_ban(
        self,
        user_id: int,
        reason: str = "спам/реклама",
        added_by: int | None = None,
        source_chat_id: int | None = None,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO shared_banlist (user_id, reason, added_by, source_chat_id, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    reason = excluded.reason,
                    added_by = excluded.added_by,
                    source_chat_id = excluded.source_chat_id,
                    created_at = excluded.created_at
                """,
                (user_id, reason.strip() or "спам/реклама", added_by, source_chat_id, now),
            )

    def remove_cas_ban(self, user_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM shared_banlist WHERE user_id = ?", (user_id,))
            return cur.rowcount > 0

    def is_cas_banned(self, user_id: int) -> CasBanEntry | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM shared_banlist WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if r is None:
            return None
        return CasBanEntry(
            user_id=int(r["user_id"]),
            reason=str(r["reason"]),
            added_by=r["added_by"],
            source_chat_id=r["source_chat_id"],
            created_at=float(r["created_at"]),
        )

    def list_cas_bans(self, limit: int = 30) -> list[CasBanEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM shared_banlist ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            CasBanEntry(
                user_id=int(r["user_id"]),
                reason=str(r["reason"]),
                added_by=r["added_by"],
                source_chat_id=r["source_chat_id"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    # --- Песочница новичков ---

    def record_newcomer(self, chat_id: int, user_id: int, joined_at: float | None = None) -> None:
        ts = joined_at if joined_at is not None else time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO newcomers (chat_id, user_id, joined_at, clean_messages)
                VALUES (?, ?, ?, 0)
                ON CONFLICT(chat_id, user_id) DO UPDATE SET
                    joined_at = excluded.joined_at,
                    clean_messages = 0
                """,
                (chat_id, user_id, ts),
            )

    def get_newcomer(self, chat_id: int, user_id: int) -> NewcomerRecord | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM newcomers WHERE chat_id = ? AND user_id = ?",
                (chat_id, user_id),
            ).fetchone()
        if r is None:
            return None
        return NewcomerRecord(
            chat_id=int(r["chat_id"]),
            user_id=int(r["user_id"]),
            joined_at=float(r["joined_at"]),
            clean_messages=int(r["clean_messages"]),
        )

    def increment_newcomer_clean(self, chat_id: int, user_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE newcomers
                SET clean_messages = clean_messages + 1
                WHERE chat_id = ? AND user_id = ?
                """,
                (chat_id, user_id),
            )

    # --- База перцептивных хешей изображений (pHash) ---

    def upsert_image_hashes(self, incident_id: int, phashes: tuple[str, ...] | list[str], label: str) -> None:
        now = time.time()
        with self._lock, self._conn:
            for phash in phashes:
                clean = phash.strip().lower()
                if not clean:
                    continue
                self._conn.execute(
                    """
                    INSERT INTO image_hashes (phash, label, incident_id, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(incident_id, phash) DO UPDATE SET
                        label = excluded.label,
                        created_at = excluded.created_at
                    """,
                    (clean, label, incident_id, now),
                )

    def match_image_phash(self, phash: str, max_distance: int = 8) -> str | None:
        clean = phash.strip().lower()
        if not clean:
            return None
        with self._lock:
            rows = self._conn.execute(
                "SELECT phash, label FROM image_hashes ORDER BY id DESC LIMIT 1000"
            ).fetchall()
        for r in rows:
            dist = hamming_distance_hex(clean, str(r["phash"]))
            if dist <= max_distance:
                return str(r["label"])
        return None

    # --- Кэш и метрики LLM ---

    def get_llm_cache(self, cache_key: str, ttl_hours: int) -> dict[str, Any] | None:
        cutoff = time.time() - max(1, ttl_hours) * 3600
        with self._lock:
            row = self._conn.execute(
                "SELECT verdict_json, created_at FROM llm_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None or float(row["created_at"]) < cutoff:
            return None
        try:
            data = _json_loads(str(row["verdict_json"]))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def set_llm_cache(self, cache_key: str, verdict: dict[str, Any]) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO llm_cache (cache_key, verdict_json, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    verdict_json = excluded.verdict_json,
                    created_at = excluded.created_at
                """,
                (cache_key, _json_dumps(verdict), now),
            )

    def record_llm_metric(
        self,
        *,
        chat_id: int,
        model: str,
        cache_hit: bool,
        latency_ms: int,
        prompt_tokens: int,
        completion_tokens: int,
        is_violation: bool,
        has_image: bool,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO llm_metrics (
                    created_at, chat_id, model, cache_hit, latency_ms,
                    prompt_tokens, completion_tokens, is_violation, has_image
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    chat_id,
                    model,
                    int(cache_hit),
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    int(is_violation),
                    int(has_image),
                ),
            )

    # --- Страйки и логи ---

    def record_strike(
        self,
        chat_id: int,
        user_id: int,
        reason: str,
        ttl_hours: int,
        rule: str = "",
    ) -> int:
        now = time.time()
        cutoff = now - max(1, ttl_hours) * 3600
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM strikes WHERE chat_id = ? AND user_id = ? AND created_at < ?",
                (chat_id, user_id, cutoff),
            )
            self._conn.execute(
                "INSERT INTO strikes (chat_id, user_id, created_at, reason, rule) VALUES (?, ?, ?, ?, ?)",
                (chat_id, user_id, now, reason, rule),
            )
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM strikes WHERE chat_id = ? AND user_id = ? AND created_at >= ?",
                (chat_id, user_id, cutoff),
            ).fetchone()
        return int(row["cnt"]) if row else 1

    def count_strikes_by_rules(
        self,
        chat_id: int,
        user_id: int,
        rules: set[str] | frozenset[str],
        ttl_hours: int,
    ) -> int:
        if not rules:
            return 0
        cutoff = time.time() - max(1, ttl_hours) * 3600
        placeholders = ",".join("?" for _ in rules)
        params: list[Any] = [chat_id, user_id, cutoff, *sorted(rules)]
        with self._lock:
            row = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM strikes "
                f"WHERE chat_id = ? AND user_id = ? AND created_at >= ? AND rule IN ({placeholders})",  # nosec B608
                params,
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def remove_latest_strike(self, chat_id: int, user_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                DELETE FROM strikes
                WHERE id = (
                    SELECT id FROM strikes
                    WHERE chat_id = ? AND user_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                )
                """,
                (chat_id, user_id),
            )

    def reset_strikes(self, chat_id: int, user_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM strikes WHERE chat_id = ? AND user_id = ?",
                (chat_id, user_id),
            )

    def log_action(
        self,
        chat_id: int,
        user_id: int,
        category: str,
        rule: str,
        reason: str,
        action: str,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO moderation_logs (created_at, chat_id, user_id, category, rule, reason, action)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now, chat_id, user_id, category, rule, reason, action),
            )

    def get_stats(self, chat_id: int | None = None) -> dict[str, int]:
        with self._lock:
            if chat_id is None or chat_id == 0:
                rows = self._conn.execute(
                    """
                    SELECT category, action, COUNT(*) AS cnt
                    FROM moderation_logs
                    GROUP BY category, action
                    """
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT category, action, COUNT(*) AS cnt
                    FROM moderation_logs
                    WHERE chat_id = ?
                    GROUP BY category, action
                    """,
                    (chat_id,),
                ).fetchall()
        stats = {"ad": 0, "flood": 0, "kicked": 0, "total": 0}
        for r in rows:
            cnt = int(r["cnt"])
            stats["total"] += cnt
            cat = r["category"]
            if cat in ("ad", "flood"):
                stats[cat] += cnt
            if "kick" in str(r["action"]):
                stats["kicked"] += cnt
        return stats

    def get_recent_logs(self, chat_id: int | None = None, limit: int = 10) -> list[ModerationLogEntry]:
        with self._lock:
            if chat_id is None or chat_id == 0:
                rows = self._conn.execute(
                    """
                    SELECT created_at, chat_id, user_id, category, rule, reason, action
                    FROM moderation_logs
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT created_at, chat_id, user_id, category, rule, reason, action
                    FROM moderation_logs
                    WHERE chat_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (chat_id, limit),
                ).fetchall()
        return [
            ModerationLogEntry(
                created_at=float(r["created_at"]),
                chat_id=int(r["chat_id"]),
                user_id=int(r["user_id"]),
                category=str(r["category"]),
                rule=str(r["rule"]),
                reason=str(r["reason"]),
                action=str(r["action"]),
            )
            for r in rows
        ]

    # --- Инциденты редакции и самообучение фильтра ---

    def create_incident(
        self,
        *,
        chat_id: int,
        chat_title: str,
        user_id: int,
        user_name: str,
        username: str,
        original_message_id: str,
        text: str,
        attachment_texts: str,
        markup_urls: tuple[str, ...],
        media_paths: tuple[str, ...],
        image_phashes: tuple[str, ...] = (),
        ocr_text: str = "",
        category: str,
        matched_rule: str,
        reason: str,
    ) -> int:
        now = time.time()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO deleted_incidents (
                    created_at, chat_id, chat_title, user_id, user_name, username,
                    original_message_id, text, attachment_texts, markup_urls_json,
                    media_paths_json, image_phashes_json, ocr_text,
                    category, matched_rule, reason, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                (
                    now,
                    chat_id,
                    chat_title,
                    user_id,
                    user_name,
                    username,
                    original_message_id,
                    text,
                    attachment_texts,
                    _json_dumps(list(markup_urls)),
                    _json_dumps(list(media_paths)),
                    _json_dumps(list(image_phashes)),
                    ocr_text,
                    category,
                    matched_rule,
                    reason,
                ),
            )
            return int(cur.lastrowid or 0)

    def set_incident_editorial_message(self, incident_id: int, editorial_message_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE deleted_incidents SET editorial_message_id = ? WHERE id = ?",
                (editorial_message_id, incident_id),
            )

    def update_incident_status(self, incident_id: int, status: str, reviewer_id: int | None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE deleted_incidents SET status = ?, reviewed_by = ? WHERE id = ?",
                (status, reviewer_id, incident_id),
            )

    def get_incident(self, incident_id: int) -> DeletedIncident | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM deleted_incidents WHERE id = ?",
                (incident_id,),
            ).fetchone()
        if r is None:
            return None
        return DeletedIncident(
            id=int(r["id"]),
            created_at=float(r["created_at"]),
            chat_id=int(r["chat_id"]),
            chat_title=str(r["chat_title"]),
            user_id=int(r["user_id"]),
            user_name=str(r["user_name"]),
            username=str(r["username"]),
            original_message_id=str(r["original_message_id"]),
            text=str(r["text"]),
            attachment_texts=str(r["attachment_texts"]),
            markup_urls=tuple(_json_loads(r["markup_urls_json"] or "[]")),
            media_paths=tuple(_json_loads(r["media_paths_json"] or "[]")),
            image_phashes=tuple(_json_loads(r["image_phashes_json"] or "[]")),
            ocr_text=str(r["ocr_text"] or ""),
            category=str(r["category"]),
            matched_rule=str(r["matched_rule"]),
            reason=str(r["reason"]),
            editorial_message_id=r["editorial_message_id"],
            status=str(r["status"]),
            reviewed_by=r["reviewed_by"],
        )

    def upsert_feedback_example(
        self,
        *,
        incident_id: int,
        chat_id: int,
        label: str,
        text: str,
        norm_text: str,
        has_image: bool,
        rule: str,
        reason: str,
        reviewer_id: int | None,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO feedback_examples (
                    incident_id, chat_id, label, text, norm_text, has_image,
                    rule, reason, reviewer_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(incident_id) DO UPDATE SET
                    label = excluded.label,
                    reviewer_id = excluded.reviewer_id,
                    created_at = excluded.created_at
                """,
                (
                    incident_id,
                    chat_id,
                    label,
                    text,
                    norm_text,
                    int(has_image),
                    rule,
                    reason,
                    reviewer_id,
                    now,
                ),
            )

    def is_approved_text(self, norm_text: str) -> bool:
        if not norm_text or len(norm_text) < 4:
            return False
        with self._lock:
            row = self._conn.execute(
                """
                SELECT label FROM feedback_examples
                WHERE norm_text = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (norm_text,),
            ).fetchone()
        return row is not None and row["label"] == "allow"

    def get_feedback_version(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(created_at), 0) AS ts FROM feedback_examples"
            ).fetchone()
        return int(row["cnt"]) * 100000 + int(float(row["ts"])) % 100000 if row else 0

    def get_recent_feedback_examples(self, limit: int = 12) -> list[FeedbackExample]:
        return self.get_all_feedback_examples(limit=limit)

    def get_all_feedback_examples(self, limit: int = 500) -> list[FeedbackExample]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM feedback_examples
                WHERE text != ''
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            FeedbackExample(
                id=int(r["id"]),
                incident_id=int(r["incident_id"]),
                chat_id=int(r["chat_id"]),
                label=str(r["label"]),
                text=str(r["text"]),
                norm_text=str(r["norm_text"]),
                has_image=bool(r["has_image"]),
                rule=str(r["rule"]),
                reason=str(r["reason"]),
                reviewer_id=r["reviewer_id"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def get_feedback_stats(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT label, COUNT(*) AS cnt FROM feedback_examples GROUP BY label"
            ).fetchall()
        stats = {"allow": 0, "block": 0, "total": 0}
        for r in rows:
            cnt = int(r["cnt"])
            lbl = str(r["label"])
            if lbl in stats:
                stats[lbl] = cnt
            stats["total"] += cnt
        return stats

    def get_quality_report(self, days: int = 7) -> dict[str, Any]:
        """Собирает метрики качества, ложных срабатываний, кэша и расхода токенов LLM за N дней."""
        cutoff = time.time() - max(1, days) * 86400
        with self._lock:
            del_rows = self._conn.execute(
                """
                SELECT category, rule, action, COUNT(*) AS cnt
                FROM moderation_logs
                WHERE created_at >= ?
                GROUP BY category, rule, action
                """,
                (cutoff,),
            ).fetchall()
            fb_rows = self._conn.execute(
                """
                SELECT label, rule, COUNT(*) AS cnt
                FROM feedback_examples
                WHERE created_at >= ?
                  AND (reviewer_id IS NULL OR reviewer_id != 0)
                GROUP BY label, rule
                """,
                (cutoff,),
            ).fetchall()
            llm_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    COALESCE(SUM(cache_hit), 0) AS cache_hits,
                    COALESCE(AVG(CASE WHEN cache_hit = 0 THEN latency_ms END), 0) AS avg_latency,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(has_image), 0) AS vision_calls
                FROM llm_metrics
                WHERE created_at >= ?
                """,
                (cutoff,),
            ).fetchone()
            cas_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM shared_banlist").fetchone()
            phash_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM image_hashes").fetchone()

        deletions_ad = 0
        deletions_flood = 0
        kicks = 0
        by_rule: dict[str, int] = {}
        for r in del_rows:
            cnt = int(r["cnt"])
            cat = str(r["category"])
            rule = str(r["rule"])
            act = str(r["action"])
            if act in {"deleted", "deleted+kicked"}:
                if cat == "ad":
                    deletions_ad += cnt
                elif cat == "flood":
                    deletions_flood += cnt
                by_rule[rule] = by_rule.get(rule, 0) + cnt
            if "kick" in act:
                kicks += cnt

        fb_block = 0
        fb_allow = 0
        fp_by_rule: dict[str, int] = {}
        for r in fb_rows:
            cnt = int(r["cnt"])
            lbl = str(r["label"])
            rule = str(r["rule"])
            if lbl == "block":
                fb_block += cnt
            elif lbl == "allow":
                fb_allow += cnt
                fp_by_rule[rule] = fp_by_rule.get(rule, 0) + cnt

        fb_total = fb_block + fb_allow
        precision = (fb_block / fb_total) if fb_total > 0 else None
        fpr = (fb_allow / fb_total) if fb_total > 0 else None

        llm_total = int(llm_row["total_calls"]) if llm_row else 0
        llm_hits = int(llm_row["cache_hits"]) if llm_row else 0
        cache_rate = (llm_hits / llm_total) if llm_total > 0 else 0.0

        return {
            "days": days,
            "deletions_total": deletions_ad + deletions_flood,
            "deletions_ad": deletions_ad,
            "deletions_flood": deletions_flood,
            "kicks": kicks,
            "top_rules": sorted(by_rule.items(), key=lambda x: -x[1])[:5],
            "fb_total": fb_total,
            "fb_block": fb_block,
            "fb_allow": fb_allow,
            "precision": precision,
            "fpr": fpr,
            "fp_by_rule": sorted(fp_by_rule.items(), key=lambda x: -x[1])[:3],
            "llm_total": llm_total,
            "llm_cache_hits": llm_hits,
            "llm_cache_rate": cache_rate,
            "llm_avg_latency_ms": int(round(float(llm_row["avg_latency"] or 0))) if llm_row else 0,
            "prompt_tokens": int(llm_row["prompt_tokens"] or 0) if llm_row else 0,
            "completion_tokens": int(llm_row["completion_tokens"] or 0) if llm_row else 0,
            "vision_calls": int(llm_row["vision_calls"] or 0) if llm_row else 0,
            "cas_count": int(cas_row["cnt"]) if cas_row else 0,
            "phash_count": int(phash_row["cnt"]) if phash_row else 0,
            "news_engagement": self.get_news_engagement_report(days=days),
        }

    # --- Отбор и пересылка новостей из канала MAX ---

    def get_kv(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM bot_kv_settings WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def set_kv(self, key: str, value: str) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO bot_kv_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def is_news_enabled(self) -> bool:
        raw = self.get_kv("news_enabled")
        if raw is None:
            return self._config.news_enabled
        return raw == "1"

    def set_news_enabled(self, enabled: bool) -> None:
        self.set_kv("news_enabled", "1" if enabled else "0")

    def get_news_schedule_state(self) -> tuple[float | None, float | None]:
        last_raw = self.get_kv("news_last_forwarded_at")
        next_raw = self.get_kv("news_next_forward_at")
        last_val = float(last_raw) if last_raw is not None else None
        next_val = float(next_raw) if next_raw is not None else None
        return last_val, next_val

    def set_news_schedule_state(self, last_forwarded_at: float, next_forward_at: float) -> None:
        self.set_kv("news_last_forwarded_at", f"{last_forwarded_at:.3f}")
        self.set_kv("news_next_forward_at", f"{next_forward_at:.3f}")

    def get_news_chat_schedule_state(self, target_chat_id: int) -> tuple[float | None, float | None]:
        last_raw = self.get_kv(f"news_last_forwarded_at:{target_chat_id}")
        next_raw = self.get_kv(f"news_next_forward_at:{target_chat_id}")
        last_val = float(last_raw) if last_raw is not None else None
        next_val = float(next_raw) if next_raw is not None else None
        return last_val, next_val

    def set_news_chat_schedule_state(
        self,
        target_chat_id: int,
        last_forwarded_at: float,
        next_forward_at: float,
    ) -> None:
        self.set_kv(f"news_last_forwarded_at:{target_chat_id}", f"{last_forwarded_at:.3f}")
        self.set_kv(f"news_next_forward_at:{target_chat_id}", f"{next_forward_at:.3f}")
        self.set_news_schedule_state(last_forwarded_at, next_forward_at)

    @staticmethod
    def _row_to_channel_news_post(row: sqlite3.Row) -> ChannelNewsPost:
        raw_chats = _json_loads(row["forwarded_chats_json"]) if row["forwarded_chats_json"] else []
        raw_cities = _json_loads(row["target_cities_json"]) if row["target_cities_json"] else []
        return ChannelNewsPost(
            message_id=str(row["message_id"]),
            channel_id=int(row["channel_id"]),
            published_at=float(row["published_at"]),
            raw_text=str(row["raw_text"]),
            clean_text=str(row["clean_text"]),
            simhash=str(row["simhash"]),
            has_media=bool(row["has_media"]),
            evaluated=bool(row["evaluated"]),
            is_irkutsk_related=bool(row["is_irkutsk_related"]),
            is_ad=bool(row["is_ad"]),
            interest_score=float(row["interest_score"]),
            eval_source=str(row["eval_source"]),
            eval_reason=str(row["eval_reason"]),
            status=str(row["status"]),
            forwarded_at=float(row["forwarded_at"]) if row["forwarded_at"] is not None else None,
            forwarded_chat_ids=tuple(int(cid) for cid in raw_chats),
            updated_at=float(row["updated_at"]),
            target_cities=tuple(str(c) for c in raw_cities),
            digest_type=str(row["digest_type"] or "none"),
        )

    def get_channel_news_post(self, message_id: str) -> ChannelNewsPost | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM channel_news_posts WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return self._row_to_channel_news_post(row) if row is not None else None

    def upsert_channel_news_post(
        self,
        *,
        message_id: str,
        channel_id: int,
        published_at: float,
        raw_text: str,
        clean_text: str,
        simhash: str,
        has_media: bool,
    ) -> ChannelNewsPost:
        now = time.time()
        has_body = bool(clean_text.strip())
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT * FROM channel_news_posts WHERE message_id = ?",
                (message_id,),
            ).fetchone()

            if existing is None:
                init_eval = 0 if has_body else 1
                init_status = "pending" if has_body else "rejected"
                init_reason = "" if has_body else "пустой пост без текста"
                init_src = "" if has_body else "local"
                self._conn.execute(
                    """
                    INSERT INTO channel_news_posts (
                        message_id, channel_id, published_at, raw_text, clean_text, simhash,
                        has_media, evaluated, is_irkutsk_related, is_ad, interest_score,
                        eval_source, eval_reason, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0.0, ?, ?, ?, ?)
                    """,
                    (
                        message_id,
                        channel_id,
                        published_at,
                        raw_text,
                        clean_text,
                        simhash,
                        int(has_media),
                        init_eval,
                        init_src,
                        init_reason,
                        init_status,
                        now,
                    ),
                )
            elif str(existing["status"]) not in {"forwarded", "deleted"} and str(existing["clean_text"]) != clean_text:
                new_eval = 0 if has_body else 1
                new_status = "pending" if has_body else "rejected"
                new_reason = "" if has_body else "пустой пост без текста"
                new_src = "" if has_body else "local"
                self._conn.execute(
                    """
                    UPDATE channel_news_posts
                    SET raw_text = ?, clean_text = ?, simhash = ?, has_media = ?,
                        evaluated = ?, is_irkutsk_related = 0, is_ad = 0, interest_score = 0.0,
                        eval_source = ?, eval_reason = ?, target_cities_json = '[]',
                        digest_type = 'none', status = ?, updated_at = ?
                    WHERE message_id = ?
                    """,
                    (
                        raw_text,
                        clean_text,
                        simhash,
                        int(has_media),
                        new_eval,
                        new_src,
                        new_reason,
                        new_status,
                        now,
                        message_id,
                    ),
                )
            row = self._conn.execute(
                "SELECT * FROM channel_news_posts WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return self._row_to_channel_news_post(row)

    def mark_channel_news_deleted(self, message_id: str) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE channel_news_posts
                SET status = 'deleted', updated_at = ?
                WHERE message_id = ? AND status != 'forwarded'
                """,
                (now, message_id),
            )

    def save_channel_news_evaluation(
        self,
        message_id: str,
        *,
        is_irkutsk_related: bool,
        is_ad: bool,
        interest_score: float,
        eval_source: str,
        eval_reason: str,
        eligible: bool,
        target_cities: Sequence[str] = (),
        digest_type: str = "none",
    ) -> None:
        now = time.time()
        status = "eligible" if eligible else "rejected"
        cities_json = _json_dumps(list(dict.fromkeys(str(c) for c in target_cities if c)))
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE channel_news_posts
                SET evaluated = 1,
                    is_irkutsk_related = ?,
                    is_ad = ?,
                    interest_score = ?,
                    eval_source = ?,
                    eval_reason = ?,
                    target_cities_json = ?,
                    digest_type = ?,
                    status = CASE WHEN status IN ('forwarded', 'deleted') THEN status ELSE ? END,
                    updated_at = ?
                WHERE message_id = ?
                """,
                (
                    int(is_irkutsk_related),
                    int(is_ad),
                    float(interest_score),
                    eval_source,
                    eval_reason,
                    cities_json,
                    digest_type or "none",
                    status,
                    now,
                    message_id,
                ),
            )

    def list_unevaluated_news_posts(
        self,
        channel_id: int,
        *,
        min_published_at: float,
        limit: int = 20,
    ) -> list[ChannelNewsPost]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM channel_news_posts
                WHERE channel_id = ?
                  AND evaluated = 0
                  AND status = 'pending'
                  AND published_at >= ?
                ORDER BY published_at DESC
                LIMIT ?
                """,
                (channel_id, min_published_at, limit),
            ).fetchall()
        return [self._row_to_channel_news_post(r) for r in rows]

    def list_eligible_news_candidates(
        self,
        channel_id: int,
        *,
        min_published_at: float,
        max_published_at: float,
        min_interest_score: float,
    ) -> list[ChannelNewsPost]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM channel_news_posts
                WHERE channel_id = ?
                  AND status = 'eligible'
                  AND is_irkutsk_related = 1
                  AND is_ad = 0
                  AND digest_type != 'other_digest'
                  AND interest_score >= ?
                  AND published_at >= ?
                  AND published_at <= ?
                ORDER BY interest_score DESC, published_at DESC
                """,
                (channel_id, min_interest_score, min_published_at, max_published_at),
            ).fetchall()
        return [self._row_to_channel_news_post(r) for r in rows]

    def list_eligible_news_candidates_for_chat(
        self,
        channel_id: int,
        target_chat_id: int,
        city: str,
        *,
        min_published_at: float,
        max_published_at: float,
        min_interest_score: float,
    ) -> list[ChannelNewsPost]:
        """Возвращает подходящие непересланные в конкретный чат посты, относящиеся к его городу."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.* FROM channel_news_posts p
                WHERE p.channel_id = ?
                  AND p.status IN ('eligible', 'forwarded')
                  AND p.is_irkutsk_related = 1
                  AND p.is_ad = 0
                  AND p.digest_type != 'other_digest'
                  AND p.interest_score >= ?
                  AND p.published_at >= ?
                  AND p.published_at <= ?
                  AND NOT EXISTS (
                      SELECT 1 FROM channel_news_deliveries d
                      WHERE d.message_id = p.message_id
                        AND d.target_chat_id = ?
                  )
                ORDER BY p.interest_score DESC, p.published_at DESC
                """,
                (channel_id, min_interest_score, min_published_at, max_published_at, target_chat_id),
            ).fetchall()

        result: list[ChannelNewsPost] = []
        for r in rows:
            post = self._row_to_channel_news_post(r)
            if post.digest_type == "evening_traffic" and city != "irkutsk":
                continue
            if city in post.target_cities:
                result.append(post)
        return result

    def list_recent_forwarded_simhashes(self, channel_id: int, *, since_ts: float) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT simhash FROM channel_news_posts
                WHERE channel_id = ?
                  AND status = 'forwarded'
                  AND forwarded_at IS NOT NULL
                  AND forwarded_at >= ?
                """,
                (channel_id, since_ts),
            ).fetchall()
        return [str(r["simhash"]) for r in rows]

    def list_recent_forwarded_simhashes_for_chat(
        self,
        channel_id: int,
        target_chat_id: int,
        *,
        since_ts: float,
    ) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.simhash
                FROM channel_news_deliveries d
                JOIN channel_news_posts p ON p.message_id = d.message_id
                WHERE d.channel_id = ?
                  AND d.target_chat_id = ?
                  AND d.forwarded_at >= ?
                """,
                (channel_id, target_chat_id, since_ts),
            ).fetchall()
        return [str(r["simhash"]) for r in rows]

    def count_forwarded_since(self, channel_id: int, since_ts: float) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM channel_news_posts
                WHERE channel_id = ?
                  AND status = 'forwarded'
                  AND forwarded_at IS NOT NULL
                  AND forwarded_at >= ?
                """,
                (channel_id, since_ts),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def count_forwarded_since_for_chat(
        self,
        channel_id: int,
        target_chat_id: int,
        since_ts: float,
    ) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM channel_news_deliveries
                WHERE channel_id = ?
                  AND target_chat_id = ?
                  AND forwarded_at >= ?
                """,
                (channel_id, target_chat_id, since_ts),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def count_forwarded_between_for_chat(
        self,
        channel_id: int,
        target_chat_id: int,
        start_ts: float,
        end_ts: float,
    ) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM channel_news_deliveries
                WHERE channel_id = ?
                  AND target_chat_id = ?
                  AND forwarded_at >= ?
                  AND forwarded_at < ?
                """,
                (channel_id, target_chat_id, start_ts, end_ts),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def has_forwarded_digest_since(
        self,
        channel_id: int,
        target_chat_id: int,
        digest_type: str,
        since_ts: float,
    ) -> bool:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM channel_news_deliveries d
                JOIN channel_news_posts p ON p.message_id = d.message_id
                WHERE d.channel_id = ?
                  AND d.target_chat_id = ?
                  AND p.digest_type = ?
                  AND d.forwarded_at >= ?
                LIMIT 1
                """,
                (channel_id, target_chat_id, digest_type, since_ts),
            ).fetchone()
        return row is not None

    def record_news_engagement_hit(
        self,
        target_chat_id: int,
        user_id: int,
        msg_ts: float,
        window_seconds: int = 3600,
    ) -> int:
        min_fwd = msg_ts - max(60, window_seconds)
        with self._lock, self._conn:
            rows = self._conn.execute(
                """
                SELECT rowid, message_id FROM channel_news_deliveries
                WHERE target_chat_id = ?
                  AND forwarded_at <= ?
                  AND forwarded_at >= ?
                """,
                (target_chat_id, msg_ts, min_fwd),
            ).fetchall()
            if not rows:
                return 0
            for r in rows:
                self._conn.execute(
                    """
                    INSERT INTO news_engagement
                        (delivery_rowid, target_chat_id, message_id, user_id, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (int(r["rowid"]), target_chat_id, str(r["message_id"]), user_id, msg_ts),
                )
        return len(rows)

    def get_news_engagement_report(self, days: int = 7) -> dict[str, Any]:
        cutoff = time.time() - max(1, days) * 86400
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    d.rowid AS delivery_rowid,
                    d.target_chat_id,
                    d.message_id,
                    d.forwarded_at,
                    p.clean_text,
                    p.digest_type,
                    p.interest_score,
                    COUNT(e.user_id) AS replies,
                    COUNT(DISTINCT e.user_id) AS unique_users
                FROM channel_news_deliveries d
                LEFT JOIN channel_news_posts p ON p.message_id = d.message_id
                LEFT JOIN news_engagement e
                    ON e.message_id = d.message_id AND e.target_chat_id = d.target_chat_id
                WHERE d.forwarded_at >= ?
                GROUP BY d.rowid
                ORDER BY unique_users DESC, replies DESC, d.forwarded_at DESC
                """,
                (cutoff,),
            ).fetchall()

        total_deliveries = len(rows)
        silent_count = 0
        by_chat: dict[int, dict[str, int]] = {}
        top_posts: list[dict[str, Any]] = []
        for r in rows:
            cid = int(r["target_chat_id"])
            replies = int(r["replies"] or 0)
            unique_users = int(r["unique_users"] or 0)
            if replies == 0:
                silent_count += 1
            stat = by_chat.setdefault(cid, {"deliveries": 0, "replies": 0, "silent": 0})
            stat["deliveries"] += 1
            stat["replies"] += replies
            if replies == 0:
                stat["silent"] += 1
            if len(top_posts) < 5:
                snippet = " ".join(str(r["clean_text"] or "").split())
                if len(snippet) > 70:
                    snippet = snippet[:70] + "…"
                top_posts.append(
                    {
                        "target_chat_id": cid,
                        "message_id": str(r["message_id"]),
                        "text_snippet": snippet,
                        "digest_type": str(r["digest_type"] or "none"),
                        "interest_score": float(r["interest_score"] or 0.0),
                        "replies": replies,
                        "unique_users": unique_users,
                    }
                )
        return {
            "total_deliveries": total_deliveries,
            "silent_count": silent_count,
            "top_posts": top_posts,
            "by_chat": by_chat,
        }

    def record_news_delivery(
        self,
        message_id: str,
        channel_id: int,
        target_chat_id: int,
        forwarded_at: float,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO channel_news_deliveries
                    (message_id, channel_id, target_chat_id, forwarded_at)
                VALUES (?, ?, ?, ?)
                """,
                (message_id, channel_id, target_chat_id, forwarded_at),
            )
            row = self._conn.execute(
                "SELECT forwarded_chats_json FROM channel_news_posts WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            existing_chats = (
                [int(c) for c in _json_loads(row["forwarded_chats_json"])]
                if row is not None and row["forwarded_chats_json"]
                else []
            )
            if target_chat_id not in existing_chats:
                existing_chats.append(target_chat_id)
            self._conn.execute(
                """
                UPDATE channel_news_posts
                SET status = 'forwarded',
                    forwarded_at = ?,
                    forwarded_chats_json = ?,
                    updated_at = ?
                WHERE message_id = ?
                """,
                (forwarded_at, _json_dumps(existing_chats), now, message_id),
            )

    def mark_news_forwarded(
        self,
        message_id: str,
        forwarded_at: float,
        chat_ids: Sequence[int],
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT channel_id FROM channel_news_posts WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            ch_id = int(row["channel_id"]) if row is not None else 0
            for cid in chat_ids:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO channel_news_deliveries
                        (message_id, channel_id, target_chat_id, forwarded_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (message_id, ch_id, int(cid), forwarded_at),
                )
            self._conn.execute(
                """
                UPDATE channel_news_posts
                SET status = 'forwarded',
                    forwarded_at = ?,
                    forwarded_chats_json = ?,
                    updated_at = ?
                WHERE message_id = ?
                """,
                (forwarded_at, _json_dumps(list(chat_ids)), now, message_id),
            )

    def mark_news_failed(self, message_id: str, reason: str) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE channel_news_posts
                SET status = 'failed',
                    eval_reason = ?,
                    updated_at = ?
                WHERE message_id = ?
                """,
                (reason[:160], now, message_id),
            )

    def list_recent_news_posts(self, channel_id: int, limit: int = 10) -> list[ChannelNewsPost]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM channel_news_posts
                WHERE channel_id = ?
                ORDER BY published_at DESC
                LIMIT ?
                """,
                (channel_id, limit),
            ).fetchall()
        return [self._row_to_channel_news_post(r) for r in rows]

    # --- Оплаченная реклама (размещение, расписание, закрепы и выручка) ---

    @staticmethod
    def _row_to_paid_ad_campaign(row: sqlite3.Row) -> PaidAdCampaign:
        try:
            raw_media = _json_loads(str(row["media_paths_json"] or "[]"))
            media_paths = tuple(str(x) for x in raw_media if x) if isinstance(raw_media, list) else ()
        except Exception:
            media_paths = ()
        try:
            raw_chats = _json_loads(str(row["target_chat_ids_json"] or "[]"))
            target_chat_ids = tuple(int(x) for x in raw_chats) if isinstance(raw_chats, list) else ()
        except Exception:
            target_chat_ids = ()
        next_pub = row["next_publish_at"]
        return PaidAdCampaign(
            id=int(row["id"]),
            created_at=float(row["created_at"]),
            created_by=int(row["created_by"]) if row["created_by"] is not None else None,
            tariff_code=str(row["tariff_code"]),
            tariff_title=str(row["tariff_title"]),
            price_rub=int(row["price_rub"]),
            text=str(row["text"] or ""),
            media_paths=media_paths,
            target_chat_ids=target_chat_ids,
            total_posts=int(row["total_posts"]),
            posts_sent=int(row["posts_sent"]),
            pin_hours=int(row["pin_hours"]),
            pin_count=int(row["pin_count"]),
            pins_used=int(row["pins_used"]),
            next_publish_at=float(next_pub) if next_pub is not None else None,
            status=str(row["status"]),
            note=str(row["note"] or ""),
        )

    @staticmethod
    def _row_to_paid_ad_pin(row: sqlite3.Row) -> PaidAdPin:
        unp = row["unpinned_at"]
        return PaidAdPin(
            id=int(row["id"]),
            campaign_id=int(row["campaign_id"]),
            chat_id=int(row["chat_id"]),
            message_id=str(row["message_id"]),
            pinned_at=float(row["pinned_at"]),
            unpin_at=float(row["unpin_at"]),
            unpinned_at=float(unp) if unp is not None else None,
            status=str(row["status"]),
        )

    def create_paid_ad_campaign(
        self,
        *,
        created_by: int | None,
        tariff_code: str,
        tariff_title: str,
        price_rub: int,
        text: str,
        media_paths: tuple[str, ...] | list[str],
        target_chat_ids: tuple[int, ...] | list[int],
        total_posts: int,
        pin_hours: int,
        pin_count: int,
        next_publish_at: float | None = None,
        note: str = "",
        created_at: float | None = None,
    ) -> int:
        ts = created_at if created_at is not None else time.time()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO paid_ad_campaigns (
                    created_at, created_by, tariff_code, tariff_title, price_rub,
                    text, media_paths_json, target_chat_ids_json,
                    total_posts, posts_sent, pin_hours, pin_count, pins_used,
                    next_publish_at, status, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, 0, ?, 'active', ?)
                """,
                (
                    ts,
                    created_by,
                    tariff_code,
                    tariff_title,
                    int(price_rub),
                    text,
                    _json_dumps(list(media_paths)),
                    _json_dumps([int(c) for c in target_chat_ids]),
                    max(1, int(total_posts)),
                    max(0, int(pin_hours)),
                    max(0, int(pin_count)),
                    next_publish_at,
                    note.strip()[:200],
                ),
            )
            return int(cur.lastrowid or 0)

    def get_paid_ad_campaign(self, campaign_id: int) -> PaidAdCampaign | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM paid_ad_campaigns WHERE id = ?",
                (campaign_id,),
            ).fetchone()
        return self._row_to_paid_ad_campaign(row) if row is not None else None

    def list_due_paid_ad_campaigns(self, now_ts: float) -> list[PaidAdCampaign]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM paid_ad_campaigns
                WHERE status = 'active'
                  AND next_publish_at IS NOT NULL
                  AND next_publish_at <= ?
                ORDER BY next_publish_at ASC, id ASC
                """,
                (now_ts,),
            ).fetchall()
        return [self._row_to_paid_ad_campaign(r) for r in rows]

    def mark_paid_ad_post_sent(
        self,
        campaign_id: int,
        *,
        posts_sent: int,
        pins_used: int,
        next_publish_at: float | None,
        completed: bool,
    ) -> None:
        new_status = "completed" if completed else "active"
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE paid_ad_campaigns
                SET posts_sent = ?,
                    pins_used = ?,
                    next_publish_at = ?,
                    status = ?
                WHERE id = ?
                """,
                (int(posts_sent), int(pins_used), None if completed else next_publish_at, new_status, campaign_id),
            )

    def cancel_paid_ad_campaign(self, campaign_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                UPDATE paid_ad_campaigns
                SET status = 'cancelled', next_publish_at = NULL
                WHERE id = ? AND status = 'active'
                """,
                (campaign_id,),
            )
            return cur.rowcount > 0

    def create_paid_ad_pin(
        self,
        campaign_id: int,
        chat_id: int,
        message_id: str,
        pinned_at: float,
        unpin_at: float,
    ) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO paid_ad_pins (
                    campaign_id, chat_id, message_id, pinned_at, unpin_at, status
                ) VALUES (?, ?, ?, ?, ?, 'pinned')
                """,
                (int(campaign_id), int(chat_id), str(message_id), float(pinned_at), float(unpin_at)),
            )
            return int(cur.lastrowid or 0)

    def list_due_paid_ad_pins(self, now_ts: float) -> list[PaidAdPin]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM paid_ad_pins
                WHERE status = 'pinned' AND unpin_at <= ?
                ORDER BY unpin_at ASC, id ASC
                """,
                (now_ts,),
            ).fetchall()
        return [self._row_to_paid_ad_pin(r) for r in rows]

    def mark_paid_ad_pin_done(
        self,
        pin_id: int,
        *,
        status: str = "unpinned",
        unpinned_at: float | None = None,
    ) -> None:
        ts = unpinned_at if unpinned_at is not None else time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE paid_ad_pins
                SET status = ?, unpinned_at = ?
                WHERE id = ?
                """,
                (status, ts, int(pin_id)),
            )

    def get_paid_ads_summary(self, days: int = 30) -> dict[str, Any]:
        cutoff = time.time() - max(1, days) * 86400.0
        with self._lock:
            rev_row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt, COALESCE(SUM(price_rub), 0) AS total
                FROM paid_ad_campaigns
                WHERE status != 'cancelled' AND created_at >= ?
                """,
                (cutoff,),
            ).fetchone()
            active_rows = self._conn.execute(
                """
                SELECT * FROM paid_ad_campaigns
                WHERE status = 'active'
                ORDER BY id DESC
                LIMIT 20
                """
            ).fetchall()
            pin_rows = self._conn.execute(
                """
                SELECT * FROM paid_ad_pins
                WHERE status = 'pinned'
                ORDER BY unpin_at ASC, id ASC
                LIMIT 30
                """
            ).fetchall()
        return {
            "days": int(days),
            "campaigns_count": int(rev_row["cnt"]) if rev_row else 0,
            "revenue_rub": int(rev_row["total"]) if rev_row else 0,
            "active_campaigns": [self._row_to_paid_ad_campaign(r) for r in active_rows],
            "active_pins": [self._row_to_paid_ad_pin(r) for r in pin_rows],
        }
