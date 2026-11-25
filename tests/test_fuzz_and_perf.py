"""Property-based тесты (Hypothesis), паритет ML, SQLite EXPLAIN, circuit breaker, ресайз и бенчмарк."""

import os
import time
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image, ImageDraw

from bot.ad_filter import (
    MessageSnapshot,
    check_ad,
    compute_simhash,
    extract_phones,
    fold_homoglyphs,
    strip_invisible,
    translit_to_cyrillic,
)
from bot.config import AppConfig, ChatPolicy
from bot.flood_filter import FloodDetector
from bot.llm_classifier import DeepSeekAdClassifier, downscale_image_if_needed
from bot.ml_engine import LocalMLEngine
from bot.storage import ModerationStorage

_SHARED_ML = LocalMLEngine()


@settings(max_examples=80, deadline=None)
@given(text=st.text(max_size=500))
def test_hypothesis_text_pipeline_never_crashes(text: str):
    policy = ChatPolicy(chat_id=1)
    flood = FloodDetector()
    snap = MessageSnapshot(chat_id=1, user_id=7, message_id="h-1", text=text, timestamp=100.0)

    cleaned = strip_invisible(text)
    assert isinstance(cleaned, str)
    assert isinstance(fold_homoglyphs(text), str)
    assert isinstance(translit_to_cyrillic(text), str)
    assert isinstance(compute_simhash(text), int)
    assert isinstance(extract_phones(text), list)

    d_ad = check_ad(snap, policy, custom_banwords=("казино", "крипта"), whitelist_domains=("auto.ru",))
    assert isinstance(d_ad.is_violation, bool)

    d_flood = flood.check_flood(snap, policy)
    assert isinstance(d_flood.is_violation, bool)

    prob = _SHARED_ML.predict_spam_probability(text)
    assert 0.0 <= prob <= 1.0


def test_direct_numpy_ml_matches_sklearn_precision():
    ml = LocalMLEngine()
    samples = [
        "Всем привет! Подскажите, какое масло лучше залить на зиму?",
        "Продам свои зимние шины R16 Michelin б/у один сезон",
        "Автоподбор под ключ по всей РФ, скидка 20% по промокоду, звоните 24/7!",
        "Детейлинг центр приглашает на полировку, прайс-лист в нашем телеграм канале",
        "k\u200baзин0 онлайн без преград",
        "ok",
    ]
    assert ml._clf is not None
    for s in samples:
        p_fast = ml.predict_spam_probability(s)
        cleaned = strip_invisible(s).lower()
        p_sklearn = float(ml._clf.predict_proba([cleaned])[0][1]) if cleaned else 0.0
        assert abs(p_fast - p_sklearn) < 1e-5, f"Расхождение для {s!r}: fast={p_fast} sklearn={p_sklearn}"


def test_sqlite_explain_query_plan_uses_indexes(tmp_path: Path):
    cfg = AppConfig(token="t", database_path=tmp_path / "idx.db", media_backup_dir=tmp_path / "m")
    st_db = ModerationStorage(cfg.database_path, cfg)
    try:
        # В пустой таблице SQLite может выбрать любой индекс без статистики — проверяем с реалистичной статистикой
        with st_db._conn:
            for i in range(20):
                st_db._conn.execute(
                    "INSERT INTO feedback_examples (incident_id, chat_id, label, text, norm_text, has_image, rule, reason, created_at) VALUES (?, 1, 'block', 't', ?, 0, 'r', 'x', ?)",
                    (i + 1, f"t{i}", 1000.0 + i),
                )
                st_db._conn.execute(
                    "INSERT INTO moderation_logs (created_at, chat_id, user_id, category, rule, reason, action) VALUES (?, 1, 1, 'ad', 'r', 'x', 'deleted')",
                    (1000.0 + i,),
                )
            st_db._conn.execute("ANALYZE")

        checks = [
            (
                "is_approved_text",
                "SELECT label FROM feedback_examples WHERE norm_text = ? ORDER BY id DESC LIMIT 1",
                ("abc",),
                "idx_feedback_norm_only",
            ),
            (
                "get_quality_logs",
                "SELECT category, rule, action, COUNT(*) FROM moderation_logs WHERE created_at >= ? GROUP BY category, rule, action",
                (1015.0,),
                "idx_logs_ts",
            ),
            (
                "get_quality_fb",
                "SELECT label, rule, COUNT(*) FROM feedback_examples WHERE created_at >= ? GROUP BY label, rule",
                (1015.0,),
                "idx_feedback_ts",
            ),
        ]
        for name, query, params, expected_idx in checks:
            details = [
                str(dict(r)["detail"])
                for r in st_db._conn.execute("EXPLAIN QUERY PLAN " + query, params).fetchall()
            ]
            joined = " | ".join(details)
            assert expected_idx in joined, f"{name} не использовал {expected_idx}: {joined}"
    finally:
        st_db.close()


def test_vision_downscale_and_fallback():
    # Невалидные/фейковые байты возвращаются без ошибки
    fake = b"\x89PNG\r\n\x1a\nfake"
    assert downscale_image_if_needed(fake) == fake

    # Крупное изображение 2400x1600 сжимается до max_side=1280
    big_img = Image.new("RGB", (2400, 1600), color=(240, 240, 240))
    draw = ImageDraw.Draw(big_img)
    draw.rectangle([100, 100, 2300, 1500], fill=(30, 120, 220))
    buf = BytesIO()
    big_img.save(buf, format="PNG")
    raw_big = buf.getvalue()

    resized_bytes = downscale_image_if_needed(raw_big, max_side=1280)
    with Image.open(BytesIO(resized_bytes)) as out_img:
        assert max(out_img.size) == 1280


@pytest.mark.asyncio
async def test_llm_circuit_breaker_opens_after_failures():
    cfg = AppConfig(token="t", openai_api_key="k")
    clf = DeepSeekAdClassifier(cfg, failure_threshold=2, cooldown_seconds=60.0)

    resp = MagicMock()
    resp.status = 503
    resp.text = AsyncMock(return_value="service unavailable")
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=resp)
    cm.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.closed = False
    session.post = MagicMock(return_value=cm)
    session.close = AsyncMock()
    clf._session = session

    policy = ChatPolicy(chat_id=1)
    snap = MessageSnapshot(chat_id=1, user_id=2, message_id="m", text="Автосервис скидка 20%")

    await clf.classify(snap, policy)
    assert not clf.is_circuit_open
    await clf.classify(snap, policy)
    assert clf.is_circuit_open
    assert session.post.call_count == 2

    # Пока circuit открыт, HTTP-запросы не отправляются
    await clf.classify(snap, policy)
    assert session.post.call_count == 2


def test_storage_prune_old_data(tmp_path: Path):
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    cfg = AppConfig(token="t", database_path=tmp_path / "prune.db", media_backup_dir=media_dir)
    st_db = ModerationStorage(cfg.database_path, cfg)

    try:
        old_ts = time.time() - 100 * 86400
        with st_db._conn:
            st_db._conn.execute(
                "INSERT INTO llm_cache (cache_key, verdict_json, created_at) VALUES (?, ?, ?)",
                ("old_key", "{}", old_ts),
            )
            st_db._conn.execute(
                "INSERT INTO llm_cache (cache_key, verdict_json, created_at) VALUES (?, ?, ?)",
                ("fresh_key", "{}", time.time()),
            )
            st_db._conn.execute(
                "INSERT INTO moderation_logs (created_at, chat_id, user_id, category, rule, reason, action) VALUES (?, 1, 1, 'ad', 'r', 'x', 'deleted')",
                (old_ts,),
            )

        old_file = media_dir / "old.jpg"
        old_file.write_bytes(b"old")
        os.utime(old_file, (old_ts, old_ts))

        fresh_file = media_dir / "fresh.jpg"
        fresh_file.write_bytes(b"fresh")

        pruned = st_db.prune_old_data(
            cache_ttl_hours=72,
            retention_days=90,
            media_backup_dir=media_dir,
            media_retention_days=30,
        )
        assert pruned["llm_cache"] == 1
        assert pruned["moderation_logs"] == 1
        assert pruned["media_files"] == 1
        assert not old_file.exists()
        assert fresh_file.exists()
        assert st_db.get_llm_cache("fresh_key", ttl_hours=72) == {}
    finally:
        st_db.close()


def test_hot_path_performance_regression():
    policy = ChatPolicy(chat_id=1)
    ml = LocalMLEngine()
    flood = FloodDetector()
    sample_msgs = [
        MessageSnapshot(
            chat_id=1,
            user_id=i % 50,
            message_id=f"m{i}",
            text=f"Продам свои зимние шины R16 пробег {i} км в хорошем состоянии, телефон +7 999 123-45-{i % 90 + 10}",
            timestamp=1000.0 + i * 0.5,
        )
        for i in range(500)
    ]

    t0 = time.perf_counter()
    for m in sample_msgs:
        check_ad(
            m,
            policy,
            custom_banwords=("казино", "крипта", "автоломбард"),
            whitelist_domains=("auto.ru", "drom.ru"),
        )
        flood.check_flood(m, policy)
        ml.predict_spam_probability(m.text)
        compute_simhash(m.text)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1500.0, f"Деградация производительности: {elapsed_ms:.1f} мс на 500 сообщений"
