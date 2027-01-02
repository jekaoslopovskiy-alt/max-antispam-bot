"""Тесты оплаченной рекламы: тарифы, расписание, автозакреп/автооткреп, выручка и мастер в Редакции."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from maxapi.enums.chat_type import ChatType

from bot.config import AppConfig
from bot.flood_filter import FloodDetector
from bot.handlers import ModerationController
from bot.paid_ads import (
    PAID_AD_TARIFFS,
    TARIFF_ORDER,
    PaidAdManager,
    compute_next_publish_time,
    should_pin_post,
)
from bot.storage import ModerationStorage, PaidAdCampaign

EDITORIAL_ID = -100000000001
CHAT_IRK = -100000000013
CHAT_ANG = -100000000011


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        token="test-token",
        editorial_chat_id=EDITORIAL_ID,
        news_target_chat_ids=(CHAT_IRK, CHAT_ANG),
        database_path=tmp_path / "paid_ads.db",
        media_backup_dir=tmp_path / "media",
    )


def _fake_bot() -> SimpleNamespace:
    seq = {"n": 0}

    async def _send_message(**kwargs):
        seq["n"] += 1
        return SimpleNamespace(
            message=SimpleNamespace(body=SimpleNamespace(mid=f"sent-mid-{seq['n']}"))
        )

    return SimpleNamespace(
        me=SimpleNamespace(user_id=999),
        send_message=AsyncMock(side_effect=_send_message),
        pin_message=AsyncMock(),
        delete_pin_message=AsyncMock(),
        get_pin_message=AsyncMock(
            return_value=SimpleNamespace(
                message=SimpleNamespace(body=SimpleNamespace(mid="sent-mid-1"))
            )
        ),
        get_list_admin_chat=AsyncMock(return_value=SimpleNamespace(members=[])),
        get_chat_by_id=AsyncMock(return_value=SimpleNamespace(title="Автомобилисты | Иркутск")),
    )


def _fake_callback(chat_id: int, editor_id: int, payload: str, bot=None) -> SimpleNamespace:
    return SimpleNamespace(
        bot=bot,
        message=SimpleNamespace(
            recipient=SimpleNamespace(chat_id=chat_id, chat_type=ChatType.CHAT),
            body=SimpleNamespace(mid="ed-1", attachments=[]),
        ),
        callback=SimpleNamespace(
            payload=payload,
            user=SimpleNamespace(user_id=editor_id, first_name="Редактор"),
        ),
        answer=AsyncMock(),
        ack=AsyncMock(),
    )


def _fake_message(chat_id: int, user_id: int, mid: str, text: str) -> SimpleNamespace:
    return SimpleNamespace(
        recipient=SimpleNamespace(chat_id=chat_id, chat_type=ChatType.CHAT),
        sender=SimpleNamespace(user_id=user_id, first_name="Редактор", username="editor", is_bot=False),
        body=SimpleNamespace(mid=mid, text=text, attachments=[], markup=[]),
        link=None,
    )


def test_tariffs_daytime_schedule_and_pin_logic():
    expected_prices = {
        "single": (600, 1, 0, 0),
        "pin24": (1000, 1, 24, 1),
        "pin48": (1500, 1, 48, 1),
        "pack12": (4000, 12, 0, 0),
        "pack12_pin2": (5000, 12, 24, 2),
    }
    assert set(TARIFF_ORDER) == set(expected_prices.keys())
    for code, (price, posts, pin_h, pin_c) in expected_prices.items():
        t = PAID_AD_TARIFFS[code]
        assert (t.price_rub, t.total_posts, t.pin_hours, t.pin_count) == (price, posts, pin_h, pin_c)

    # Ночное время после +60 часов должно сдвигаться на дневное окно 10:00–20:00
    night_base = datetime(2026, 12, 1, 15, 0).timestamp()
    next_ts = compute_next_publish_time(night_base, interval_hours=60.0)
    next_dt = datetime.fromtimestamp(next_ts)
    assert 10 <= next_dt.hour < 20

    camp = PaidAdCampaign(
        id=1,
        created_at=night_base,
        created_by=1,
        tariff_code="pack12_pin2",
        tariff_title="Месячный пакет + 2 закрепа",
        price_rub=5000,
        text="Реклама",
        media_paths=(),
        target_chat_ids=(CHAT_IRK,),
        total_posts=12,
        posts_sent=0,
        pin_hours=24,
        pin_count=2,
        pins_used=0,
        next_publish_at=None,
        status="active",
        note="",
    )
    assert should_pin_post(camp, 1) is True
    assert should_pin_post(camp, 2) is False
    assert should_pin_post(camp, 7) is True
    assert should_pin_post(camp, 12) is False


@pytest.mark.asyncio
async def test_paid_ad_manager_publish_pin_unpin_and_revenue(tmp_path: Path):
    cfg = _make_config(tmp_path)
    storage = ModerationStorage(cfg.database_path, cfg)
    manager = PaidAdManager(cfg, storage)
    bot = _fake_bot()

    try:
        camp_id = storage.create_paid_ad_campaign(
            created_by=300,
            tariff_code="pin24",
            tariff_title="Закреп 24 часа",
            price_rub=1000,
            text="Автосервис со скидкой!",
            media_paths=(),
            target_chat_ids=(CHAT_IRK,),
            total_posts=1,
            pin_hours=24,
            pin_count=1,
        )
        camp = storage.get_paid_ad_campaign(camp_id)
        assert camp is not None

        now = 1_700_000_000.0
        res = await manager.publish_campaign_post(bot, camp, now_ts=now)
        assert res["sent_chats"] == [CHAT_IRK]
        assert res["pinned_chats"] == [CHAT_IRK]
        assert res["completed"] is True
        bot.pin_message.assert_awaited_once()

        # До срока открепа не снимается
        assert await manager.process_due_pins(bot, now_ts=now + 3600) == 0
        # После 24 часов проверяет текущий закреп и снимает
        assert await manager.process_due_pins(bot, now_ts=now + 24 * 3600 + 10) == 1
        bot.delete_pin_message.assert_awaited_once_with(CHAT_IRK)

        summary = storage.get_paid_ads_summary(days=30)
        assert summary["campaigns_count"] == 1
        assert summary["revenue_rub"] == 1000
        assert "1 000 ₽" in manager.format_ads_dashboard()
    finally:
        storage.close()


@pytest.mark.asyncio
async def test_editorial_paid_ads_wizard_end_to_end(tmp_path: Path):
    cfg = _make_config(tmp_path)
    storage = ModerationStorage(cfg.database_path, cfg)
    controller = ModerationController(cfg, storage, FloodDetector())
    bot = _fake_bot()

    try:
        # 1. /ads открывает раздел с кнопкой добавления рекламы
        await controller.process_message(
            bot, _fake_message(EDITORIAL_ID, 300, "c-ads", "/ads"), timestamp_ms=1_000_000
        )
        kb = bot.send_message.call_args.kwargs["attachments"][0]
        payloads = [b.payload for row in kb.payload.buttons for b in row]
        assert "adpub:new:0" in payloads

        # 2. Нажатие "➕ Закинуть рекламу" переводит бота в ожидание поста
        cb_new = _fake_callback(EDITORIAL_ID, 300, "adpub:new:0", bot=bot)
        await controller.handle_callback(cb_new)

        # 3. Редактор скидывает рекламный пост -> бот присылает выбор тарифа
        await controller.process_message(
            bot,
            _fake_message(EDITORIAL_ID, 300, "ad-drop", "Скидка 20% на замену масла!"),
            timestamp_ms=1_001_000,
        )
        tariff_kb = bot.send_message.call_args.kwargs["attachments"][0]
        tariff_payload = next(
            b.payload
            for row in tariff_kb.payload.buttons
            for b in row
            if b.payload.endswith(":pack12_pin2")
        )

        # 4. Выбор тарифа "Месячный пакет + 2 закрепа" (5000 ₽) -> выбор чатов
        cb_tariff = _fake_callback(EDITORIAL_ID, 300, tariff_payload, bot=bot)
        await controller.handle_callback(cb_tariff)
        chat_kb = cb_tariff.answer.call_args.kwargs["attachments"][0]
        go_payload = next(
            b.payload
            for row in chat_kb.payload.buttons
            for b in row
            if b.payload.startswith("adpub:go:")
        )

        # 5. Публикация -> создаётся кампания, пост уходит в оба чата, выручка = 5000 ₽
        cb_go = _fake_callback(EDITORIAL_ID, 300, go_payload, bot=bot)
        await controller.handle_callback(cb_go)

        summary = storage.get_paid_ads_summary(days=30)
        assert summary["campaigns_count"] == 1
        assert summary["revenue_rub"] == 5000
        camp = summary["active_campaigns"][0]
        assert camp.posts_sent == 1
        assert camp.total_posts == 12
        assert camp.next_publish_at is not None
        assert storage.matches_allowed_ad(CHAT_IRK, "Скидка 20% на замену масла!")
    finally:
        storage.close()


@pytest.mark.asyncio
async def test_publish_all_chats_failed_does_not_burn_post(tmp_path: Path):
    cfg = _make_config(tmp_path)
    storage = ModerationStorage(cfg.database_path, cfg)
    manager = PaidAdManager(cfg, storage)
    bot = _fake_bot()
    bot.send_message.side_effect = RuntimeError("network down")

    try:
        camp_id = storage.create_paid_ad_campaign(
            created_by=300,
            tariff_code="single",
            tariff_title="Обычный пост",
            price_rub=600,
            text="Реклама сервиса",
            media_paths=(),
            target_chat_ids=(CHAT_IRK, CHAT_ANG),
            total_posts=1,
            pin_hours=0,
            pin_count=0,
        )
        camp = storage.get_paid_ad_campaign(camp_id)
        assert camp is not None

        res = await manager.publish_campaign_post(bot, camp, now_ts=1000.0)
        assert res["sent_chats"] == []
        assert len(res["failed_chats"]) == 2
        assert res["post_idx"] == 0
        assert res["completed"] is False
        assert res["next_publish_at"] == pytest.approx(2800.0)

        reloaded = storage.get_paid_ad_campaign(camp_id)
        assert reloaded is not None
        assert reloaded.posts_sent == 0
        assert reloaded.status == "active"
        assert reloaded.next_publish_at == pytest.approx(2800.0)
    finally:
        storage.close()


def test_build_deletion_warning_text_variants():
    from bot.ad_filter import ModerationDecision
    from bot.handlers import build_deletion_warning_text

    ad_dec = ModerationDecision(
        is_violation=True,
        category="ad",
        matched_rule="hard_ad_pattern",
        reason="признаки рекламы",
    )
    with_contact = build_deletion_warning_text(ad_dec, ad_contact="@apapore")
    assert "600 ₽" in with_contact
    assert "1 000 ₽" in with_contact
    assert "4 000 ₽" in with_contact
    assert "@apapore" in with_contact

    without_contact = build_deletion_warning_text(ad_dec, ad_contact="")
    assert "администратору чата" in without_contact

    competitor = ModerationDecision(
        is_violation=True,
        category="ad",
        matched_rule="competitor_channel",
        reason="сторонний канал",
    )
    assert "600 ₽" not in build_deletion_warning_text(competitor, ad_contact="@apapore")

    flood = ModerationDecision(
        is_violation=True,
        category="flood",
        matched_rule="rate_limit",
        reason="слишком частые сообщения",
    )
    assert "600 ₽" not in build_deletion_warning_text(flood, ad_contact="@apapore")
