"""Тесты ML/LLM-классификатора DeepSeek: кэш, метрики токенов, RAG и фото без текста."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot.ad_filter import MessageSnapshot
from bot.config import AppConfig, ChatPolicy
from bot.llm_classifier import DeepSeekAdClassifier, detect_image_mime, parse_llm_verdict
from bot.storage import FeedbackExample, ModerationStorage


def _make_mock_session(status: int, body_dict: dict) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.text = AsyncMock(return_value=json.dumps(body_dict, ensure_ascii=False))

    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=resp)
    cm.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.closed = False
    session.post = MagicMock(return_value=cm)
    session.close = AsyncMock()
    return session


def test_parse_verdict_and_mime():
    assert detect_image_mime(b"\x89PNG\r\n\x1a\nxxxx") == "image/png"
    assert detect_image_mime(b"\xff\xd8\xff\xe0xxxx") == "image/jpeg"
    assert detect_image_mime(b"RIFF1234WEBP") == "image/webp"

    parsed = parse_llm_verdict(
        '```json\n{"is_violation": true, "ad_type": "commercial", "reason": "реклама СТО", "confidence": 0.95}\n```'
    )
    assert parsed is not None
    assert parsed["is_violation"] is True
    assert parsed["ad_type"] == "commercial"


@pytest.mark.asyncio
async def test_llm_cache_hit_and_metrics_recorded(tmp_path: Path):
    cfg = AppConfig(
        token="t",
        openai_api_key="k",
        database_path=tmp_path / "llm.db",
        media_backup_dir=tmp_path / "media",
    )
    storage = ModerationStorage(cfg.database_path, cfg)
    clf = DeepSeekAdClassifier(cfg, storage=storage)
    clf._session = _make_mock_session(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "is_violation": True,
                                "ad_type": "commercial",
                                "reason": "реклама детейлинга",
                                "confidence": 0.93,
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 210, "completion_tokens": 28},
        },
    )

    try:
        policy = ChatPolicy(chat_id=1, allow_private_ads=True, llm_confidence=0.75)
        snap = MessageSnapshot(
            chat_id=1,
            user_id=55,
            message_id="m-1",
            text="Детейлинг студия скидка 20%!",
        )
        rag = [
            FeedbackExample(
                id=1,
                incident_id=10,
                chat_id=1,
                label="block",
                text="Полировка и керамика со скидкой в студии",
                norm_text="полировка и керамика со скидкой в студии",
                has_image=False,
                rule="llm_text_ad",
                reason="",
                reviewer_id=1,
                created_at=1.0,
            )
        ]

        # 1-й вызов идёт в API
        res1 = await clf.classify(snap, policy, feedback_examples=rag, feedback_version=1)
        assert res1.is_violation
        assert clf._session.post.call_count == 1
        sent_sys = clf._session.post.call_args.kwargs["json"]["messages"][0]["content"]
        assert "Полировка и керамика со скидкой" in sent_sys

        # 2-й вызов с тем же текстом берётся из кэша без HTTP-запроса
        res2 = await clf.classify(snap, policy, feedback_examples=rag, feedback_version=1)
        assert res2.is_violation
        assert clf._session.post.call_count == 1

        report = storage.get_quality_report(days=7)
        assert report["llm_total"] == 2
        assert report["llm_cache_hits"] == 1
        assert report["prompt_tokens"] == 210
        assert report["completion_tokens"] == 28
    finally:
        storage.close()


@pytest.mark.asyncio
async def test_llm_blocks_image_without_text_and_allows_private():
    cfg = AppConfig(token="t", openai_api_key="k")
    clf = DeepSeekAdClassifier(cfg)
    clf._session = _make_mock_session(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "is_violation": True,
                                "ad_type": "commercial",
                                "reason": "рекламный баннер автосервиса",
                                "confidence": 0.94,
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        },
    )

    policy = ChatPolicy(chat_id=1, allow_private_ads=True, llm_confidence=0.75)
    snap = MessageSnapshot(
        chat_id=1,
        user_id=55,
        message_id="m-img",
        text="",
        image_urls=("https://cdn.example/banner.png",),
    )

    fetcher = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nfake-png-bytes")
    decision = await clf.classify(snap, policy, image_fetcher=fetcher, image_phashes=("aabbccdd11223344",))
    assert decision.is_violation
    assert decision.matched_rule == "llm_vision_ad"


@pytest.mark.asyncio
async def test_llm_receives_reply_and_recent_context_for_marketplace_recommendation(tmp_path: Path):
    cfg = AppConfig(
        token="t",
        openai_api_key="k",
        database_path=tmp_path / "llm_ctx.db",
        media_backup_dir=tmp_path / "media",
    )
    storage = ModerationStorage(cfg.database_path, cfg)
    clf = DeepSeekAdClassifier(cfg, storage=storage)
    clf._session = _make_mock_session(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "is_violation": False,
                                "ad_type": "none",
                                "reason": "рекомендация товара по запросу участника",
                                "confidence": 0.92,
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        },
    )

    try:
        policy = ChatPolicy(chat_id=1, allow_marketplace_links=True, llm_confidence=0.75)
        snap = MessageSnapshot(
            chat_id=1,
            user_id=55,
            message_id="m-ozon",
            text="Я вот такой брал на озоне, отлично качает https://ozon.ru/t/12345",
            reply_to_text="Подскажите нормальный автокомпрессор с озона?",
            reply_to_other_user=True,
        )
        decision = await clf.classify(
            snap,
            policy,
            recent_chat_context=("Кто каким компрессором пользуется?",),
            extra_urls=("https://ozon.ru/t/12345",),
            feedback_version=1,
        )
        assert not decision.is_violation
        sent_payload = clf._session.post.call_args.kwargs["json"]
        sys_prompt = sent_payload["messages"][0]["content"]
        user_text = sent_payload["messages"][1]["content"][0]["text"]
        assert "Ozon, Wildberries" in sys_prompt
        assert "Подскажите нормальный автокомпрессор с озона?" in user_text
        assert "Кто каким компрессором пользуется?" in user_text
        assert "https://ozon.ru/t/12345" in user_text
    finally:
        storage.close()


def test_llm_system_prompt_allows_forwarded_news_with_channel_footer():
    from bot.llm_classifier import _build_system_prompt

    prompt = _build_system_prompt(allow_private_ads=True)
    assert "ПЕРЕСЛАННЫЕ НОВОСТИ" in prompt
    assert "ДТП 38" in prompt
