"""Тесты управления из редакции, CAS, pHash-блокировки, самообучения и метрик."""

import logging
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from maxapi.enums.chat_type import ChatType
from maxapi.enums.message_link_type import MessageLinkType
from maxapi.types.attachments import Image
from PIL import Image as PILImage

from bot.ad_filter import ModerationDecision
from bot.config import AppConfig
from bot.flood_filter import FloodDetector
from bot.handlers import ModerationController, build_editorial_keyboard
from bot.main import configure_logging
from bot.media_analyzer import ImageAnalysis, compute_phash
from bot.storage import ModerationStorage

EDITORIAL_ID = -81608972256578


def _make_test_png() -> bytes:
    img = PILImage.new("RGB", (64, 64), color=(200, 50, 50))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_config(tmp_path: Path, *, openai_api_key: str | None = None) -> AppConfig:
    return AppConfig(
        token="test-token",
        editorial_chat_id=EDITORIAL_ID,
        openai_api_key=openai_api_key,
        database_path=tmp_path / "test.db",
        media_backup_dir=tmp_path / "media",
        log_file=tmp_path / "logs" / "bot.log",
        default_warn_in_chat=False,
        default_strikes_to_kick=0,
        default_enable_ocr=False,
        default_enable_unshorten=False,
        default_enable_dnsbl=False,
    )


def _fake_bot(bot_id: int = 1, admin_ids: tuple[int, ...] = (500,), img_bytes: bytes | None = None) -> SimpleNamespace:
    bot = SimpleNamespace()
    bot.me = SimpleNamespace(user_id=bot_id)
    bot.delete_message = AsyncMock()
    bot.kick_chat_member = AsyncMock()
    bot.send_message = AsyncMock(
        return_value=SimpleNamespace(message=SimpleNamespace(body=SimpleNamespace(mid="ed-mid-1")))
    )
    bot.download_bytes = AsyncMock(return_value=img_bytes or _make_test_png())
    bot.get_chat_by_id = AsyncMock(return_value=SimpleNamespace(title="Автомобилисты | Иркутск"))
    bot.get_list_admin_chat = AsyncMock(
        return_value=SimpleNamespace(
            members=[SimpleNamespace(user_id=uid) for uid in admin_ids],
            marker=None,
        )
    )
    return bot


def _fake_message(
    chat_id: int,
    user_id: int,
    mid: str,
    text: str,
    chat_type: ChatType = ChatType.CHAT,
    first_name: str = "User",
    attachments: list | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        sender=SimpleNamespace(
            user_id=user_id,
            first_name=first_name,
            last_name="",
            username="user_nick",
            is_bot=False,
        ),
        recipient=SimpleNamespace(chat_id=chat_id, chat_type=chat_type),
        body=SimpleNamespace(mid=mid, text=text, markup=[], attachments=attachments or []),
        link=None,
    )


def _fake_callback(chat_id: int, editor_id: int, payload: str, text: str = "card") -> SimpleNamespace:
    cb_event = SimpleNamespace()
    cb_event.bot = _fake_bot()
    cb_event.message = _fake_message(chat_id=chat_id, user_id=1, mid="ed-mid-1", text=text)
    cb_event.callback = SimpleNamespace(
        callback_id="cb-1",
        payload=payload,
        user=SimpleNamespace(user_id=editor_id, first_name="Редактор"),
    )
    cb_event.answer = AsyncMock()
    cb_event.ack = AsyncMock()
    return cb_event


@pytest.mark.asyncio
async def test_blocks_dm_and_group_commands_allows_editorial_only(tmp_path: Path):
    cfg = _make_config(tmp_path)
    storage = ModerationStorage(cfg.database_path, cfg)
    controller = ModerationController(cfg, storage, FloodDetector())
    bot = _fake_bot(admin_ids=(500,))

    try:
        dm_msg = _fake_message(chat_id=9001, user_id=77, mid="dm-1", text="/help", chat_type=ChatType.DIALOG)
        await controller.process_message(bot, dm_msg, timestamp_ms=1_000_000)
        bot.send_message.assert_not_awaited()

        grp_cmd = _fake_message(chat_id=20, user_id=500, mid="gc-1", text="/banword add крипта")
        await controller.process_message(bot, grp_cmd, timestamp_ms=1_001_000)
        bot.send_message.assert_not_awaited()
        assert "крипта" not in storage.list_banwords(20)

        ed_cmd = _fake_message(chat_id=EDITORIAL_ID, user_id=300, mid="ec-1", text="/banword add крипта")
        await controller.process_message(bot, ed_cmd, timestamp_ms=1_002_000)
        assert "крипта" in storage.list_banwords(20)
        assert bot.send_message.call_args.kwargs["chat_id"] == EDITORIAL_ID

        # Команды /metrics, /cas, /sandbox
        await controller.process_message(
            bot, _fake_message(EDITORIAL_ID, 300, "ec-3", "/metrics 7"), timestamp_ms=1_002_100
        )
        assert "Отчёт и статистика" in bot.send_message.call_args.kwargs["text"]

        await controller.process_message(
            bot, _fake_message(EDITORIAL_ID, 300, "ec-4", "/cas add 777 злостный спамер"), timestamp_ms=1_002_200
        )
        assert storage.is_cas_banned(777) is not None
    finally:
        storage.close()


@pytest.mark.asyncio
async def test_phash_instant_block_and_cas_join_kick(tmp_path: Path):
    png = _make_test_png()
    phash = compute_phash(png)
    cfg = _make_config(tmp_path, openai_api_key="test-key")
    storage = ModerationStorage(cfg.database_path, cfg)

    fake_llm = SimpleNamespace(
        is_configured=True,
        classify=AsyncMock(
            return_value=ModerationDecision(
                is_violation=True,
                category="ad",
                reason="рекламный баннер",
                matched_rule="llm_vision_ad",
                score=9,
            )
        ),
    )
    fake_media = SimpleNamespace(
        analyze=AsyncMock(return_value=ImageAnalysis(phash=phash, qr_texts=(), qr_urls=(), ocr_text=""))
    )
    controller = ModerationController(
        cfg, storage, FloodDetector(), llm_classifier=fake_llm, media_analyzer=fake_media
    )
    bot = _fake_bot(admin_ids=(500,), img_bytes=png)

    try:
        img_att = Image(
            type="image",
            payload={"photo_id": 123, "token": "tok", "url": "https://i.oneme.ru/ad.jpg"},
        )
        # 1. Первый баннер идёт в LLM, затем редактор подтверждает «Правильно определено»
        msg1 = _fake_message(chat_id=-76203331680995, user_id=77, mid="img-1", text="", attachments=[img_att])
        await controller.process_message(bot, msg1, timestamp_ms=1_000_000)
        assert fake_llm.classify.await_count == 1
        bot.delete_message.assert_awaited_once_with(message_id="img-1")

        cb_right = _fake_callback(EDITORIAL_ID, editor_id=300, payload="mod:right:1")
        await controller.handle_callback(cb_right)

        # 2. Повторная отправка этой же картинки блокируется мгновенно по pHash БЕЗ вызова LLM!
        msg2 = _fake_message(chat_id=-76241528224483, user_id=78, mid="img-2", text="", attachments=[img_att])
        await controller.process_message(bot, msg2, timestamp_ms=1_005_000)
        assert fake_llm.classify.await_count == 1
        bot.delete_message.assert_awaited_with(message_id="img-2")

        # 3. Кик из редакции заносит пользователя в Local CAS -> при входе в другой чат авто-кик
        cb_kick = _fake_callback(EDITORIAL_ID, editor_id=300, payload="mod:kick:1")
        await controller.handle_callback(cb_kick)
        assert storage.is_cas_banned(77) is not None

        join_event = SimpleNamespace(
            bot=bot,
            chat_id=-76169630317283,
            user=SimpleNamespace(user_id=77, first_name="Spammer"),
            chat=SimpleNamespace(title="Автомобилисты | Ангарск"),
        )
        await controller.handle_user_added(join_event)
        bot.kick_chat_member.assert_awaited_once_with(
            chat_id=-76169630317283, user_id=77, block=False
        )
    finally:
        storage.close()


def test_file_logging_writes_to_disk(tmp_path: Path):
    log_path = tmp_path / "logs" / "bot.log"
    actions_path = tmp_path / "logs" / "actions.log"
    configure_logging(log_path, "INFO", actions_path)
    logging.getLogger("test.audit").info("TEST_AUDIT_EVENT action=ok")
    logging.getLogger("bot.actions").info("MESSAGE_ALLOWED chat=1 user=2 text='ok'")
    for lg in (logging.getLogger(), logging.getLogger("bot.actions")):
        for h in lg.handlers:
            h.flush()
            h.close()
        lg.handlers.clear()

    content = log_path.read_text(encoding="utf-8")
    actions_content = actions_path.read_text(encoding="utf-8")
    assert "TEST_AUDIT_EVENT action=ok" in content
    assert "MESSAGE_ALLOWED chat=1 user=2 text='ok'" in content
    assert "MESSAGE_ALLOWED chat=1 user=2 text='ok'" in actions_content
    assert "TEST_AUDIT_EVENT action=ok" not in actions_content


@pytest.mark.asyncio
async def test_incident_card_extended_buttons_and_control_panel(tmp_path: Path):
    cfg = _make_config(tmp_path)
    storage = ModerationStorage(cfg.database_path, cfg)
    controller = ModerationController(cfg, storage, FloodDetector())
    bot = _fake_bot(admin_ids=(500,))

    try:
        # Создаём инцидент с запрещённой ссылкой
        chat_id = -76203331680995
        msg = _fake_message(
            chat_id=chat_id,
            user_id=77,
            mid="ad-link-1",
            text="Заходите на https://example-promo.ru/sale",
        )
        await controller.process_message(bot, msg, timestamp_ms=1_000_000)
        bot.delete_message.assert_awaited_once_with(message_id="ad-link-1")

        # Проверяем, что карточка в редакцию ушла с расширенной клавиатурой (включая домен и пульт)
        sent_atts = bot.send_message.call_args.kwargs["attachments"]
        kb_att = sent_atts[-1]
        payloads = [btn.payload for row in kb_att.payload.buttons for btn in row]
        assert "mod:kick:1" in payloads
        assert "mod:restore:1" in payloads
        assert "mod:wrong:1" in payloads
        assert "mod:right:1" in payloads
        assert "mod:exempt:1" in payloads
        assert "mod:wl:1" in payloads
        assert f"ctrl:open:{chat_id}" in payloads
        assert "ctrl:open:0" in payloads

        # Нажимаем "Разрешить домен" и "В исключения"
        cb_wl = _fake_callback(EDITORIAL_ID, editor_id=300, payload="mod:wl:1")
        await controller.handle_callback(cb_wl)
        assert "example-promo.ru" in storage.list_whitelist_domains(chat_id)
        cb_wl.answer.assert_awaited_once()

        cb_ex = _fake_callback(EDITORIAL_ID, editor_id=300, payload="mod:exempt:1")
        await controller.handle_callback(cb_ex)
        assert storage.is_exempt_user(chat_id, 77)
        # Кнопка на обновлённой клавиатуре должна переключиться на mod:unexempt:1
        upd_atts = cb_ex.answer.call_args.kwargs["attachments"]
        upd_payloads = [btn.payload for row in upd_atts[0].payload.buttons for btn in row]
        assert "mod:unexempt:1" in upd_payloads

        cb_unex = _fake_callback(EDITORIAL_ID, editor_id=300, payload="mod:unexempt:1")
        await controller.handle_callback(cb_unex)
        assert not storage.is_exempt_user(chat_id, 77)

        # Команда /help также прикладывает кнопку открытия пульта
        await controller.process_message(
            bot, _fake_message(EDITORIAL_ID, 300, "ec-help", "/help"), timestamp_ms=1_001_500
        )
        assert "ctrl:open:0" in [
            btn.payload
            for row in bot.send_message.call_args.kwargs["attachments"][0].payload.buttons
            for btn in row
        ]

        # Команда /panel открывает пульт управления
        await controller.process_message(
            bot, _fake_message(EDITORIAL_ID, 300, "ec-panel", "/panel"), timestamp_ms=1_002_000
        )
        assert "Пульт управления ботом" in bot.send_message.call_args.kwargs["text"]
        panel_kb = bot.send_message.call_args.kwargs["attachments"][0]
        panel_payloads = [btn.payload for row in panel_kb.payload.buttons for btn in row]
        assert "ctrl:mod:0" in panel_payloads
        assert "ctrl:chats:0" in panel_payloads
        # Главное меню: строго по одной широкой кнопке в ряд (не обрезается на телефоне)
        assert all(len(row) == 1 for row in panel_kb.payload.buttons)

        # Переход в раздел «Модерация и правила» открывает переключатели политики
        cb_mod = _fake_callback(EDITORIAL_ID, editor_id=300, payload="ctrl:mod:0")
        cb_mod.bot = bot
        await controller.handle_callback(cb_mod)
        cb_mod.answer.assert_awaited_once()
        mod_atts = cb_mod.answer.call_args.kwargs["attachments"]
        mod_payloads = [btn.payload for row in mod_atts[0].payload.buttons for btn in row]
        assert "ctrl:tog_mod:0" in mod_payloads
        assert "ctrl:tog_raid:0" in mod_payloads
        assert "ctrl:cyc_llm:0" in mod_payloads
        assert "ctrl:cyc_str:0" in mod_payloads
        assert "ctrl:panel:0" in mod_payloads
        # Все переключатели настроек — по одной кнопке в ряд, нижняя навигация — 2 короткие кнопки
        assert all(len(row) == 1 for row in mod_atts[0].payload.buttons[:-1])
        assert len(mod_atts[0].payload.buttons[-1]) == 2
        for row in kb_att.payload.buttons:
            if len(row) == 2:
                assert all(len(btn.text) <= 13 for btn in row)

        # Клик по ctrl:open:<chat_id> открывает новое сообщение-пульт для конкретного чата
        cb_open = _fake_callback(EDITORIAL_ID, editor_id=300, payload=f"ctrl:open:{chat_id}")
        cb_open.bot = bot
        await controller.handle_callback(cb_open)
        cb_open.ack.assert_awaited_once()
        assert "Автомобилисты | Иркутск" in bot.send_message.call_args.kwargs["text"]

        # Переключения настроек через кнопки пульта для конкретного чата
        for pl in (
            f"ctrl:tog_mod:{chat_id}",
            f"ctrl:cyc_llm:{chat_id}",
            f"ctrl:cyc_str:{chat_id}",
            f"ctrl:tog_priv:{chat_id}",
            f"ctrl:tog_links:{chat_id}",
            f"ctrl:tog_fwd:{chat_id}",
            f"ctrl:tog_ml:{chat_id}",
            f"ctrl:tog_ocr:{chat_id}",
            f"ctrl:cyc_kick:{chat_id}",
            f"ctrl:tog_raid:{chat_id}",
        ):
            cb = _fake_callback(EDITORIAL_ID, editor_id=300, payload=pl)
            cb.bot = bot
            await controller.handle_callback(cb)
            cb.answer.assert_awaited_once()

        pol = storage.get_policy(chat_id)
        assert pol.enabled is False
        assert pol.llm_mode == "all"
        assert pol.ad_strictness == "high"
        assert pol.allow_private_ads is False
        assert pol.block_links is False
        assert pol.block_forwards_with_ads is False
        assert pol.enable_local_ml is False
        assert pol.enable_ocr is True
        assert pol.strikes_to_kick == 3
        assert controller.behavior.is_raid_active(chat_id) is True

        # Навигация по разделам пульта: чаты, метрики, логи, CAS, обучение
        for nav_pl in (f"ctrl:chats:{chat_id}", "ctrl:metrics:30", f"ctrl:logs:{chat_id}", "ctrl:cas:0", "ctrl:learn:0"):
            cb_nav = _fake_callback(EDITORIAL_ID, editor_id=300, payload=nav_pl)
            cb_nav.bot = bot
            await controller.handle_callback(cb_nav)
            cb_nav.answer.assert_awaited_once()

        # Нажатие вне редакции игнорируется
        cb_foreign = _fake_callback(chat_id, editor_id=300, payload="ctrl:tog_mod:0")
        await controller.handle_callback(cb_foreign)
        cb_foreign.answer.assert_not_awaited()
        cb_foreign.ack.assert_not_awaited()
        assert storage.get_policy(0).enabled is True

        # Обратная совместимость build_editorial_keyboard(incident_id)
        basic_kb = build_editorial_keyboard(5)
        assert len(basic_kb.payload.buttons) >= 3
    finally:
        storage.close()


@pytest.mark.asyncio
async def test_marketplace_recommendation_with_reply_and_paid_ad_exemptions(tmp_path: Path):
    cfg = _make_config(tmp_path, openai_api_key="test-key")
    storage = ModerationStorage(cfg.database_path, cfg)
    fake_llm = SimpleNamespace(
        is_configured=True,
        classify=AsyncMock(
            return_value=ModerationDecision(is_violation=False)
        ),
    )
    controller = ModerationController(cfg, storage, FloodDetector(), llm_classifier=fake_llm)
    bot = _fake_bot(admin_ids=(500,))

    try:
        chat1 = -76203331680995
        chat2 = -76241528224483

        # 1. Участник просит порекомендовать вещь, другой отвечает ссылкой на Ozon -> LLM получает reply_to_text и разрешает
        req_msg = _fake_message(chat1, user_id=101, mid="req-1", text="Посоветуйте хороший видеорегистратор?")
        await controller.process_message(bot, req_msg, timestamp_ms=1_000_000)

        reply_msg = _fake_message(
            chat1,
            user_id=102,
            mid="rep-1",
            text="Вот такой ставил себе https://www.ozon.ru/product/reg-12345",
        )
        reply_msg.link = SimpleNamespace(
            type=MessageLinkType.REPLY,
            sender=SimpleNamespace(user_id=101, first_name="Иван", is_bot=False),
            chat_id=chat1,
            message=SimpleNamespace(text="Посоветуйте хороший видеорегистратор?"),
        )
        await controller.process_message(bot, reply_msg, timestamp_ms=1_005_000)
        bot.delete_message.assert_not_awaited()
        assert fake_llm.classify.await_count >= 1
        assert fake_llm.classify.call_args.args[0].reply_to_text == "Посоветуйте хороший видеорегистратор?"

        # 2. В другом чате другой участник скидывает другую ссылку на Wildberries -> кросс-чат фильтр не ложносрабатывает
        wb_msg = _fake_message(
            chat2,
            user_id=202,
            mid="wb-2",
            text="Я коврики здесь брал https://www.wildberries.ru/catalog/55555/detail.aspx",
        )
        await controller.process_message(bot, wb_msg, timestamp_ms=1_010_000)
        bot.delete_message.assert_not_awaited()

        # 3. Команда /allow_ad <user_id> <days> <note> разрешает любую рекламу от этого пользователя
        await controller.process_message(
            bot,
            _fake_message(EDITORIAL_ID, 300, "ec-allow-ad", "/allow_ad 77175845 30 мандарины"),
            timestamp_ms=1_015_000,
        )
        assert storage.is_exempt_user(chat1, 77175845)
        mandarin_ad = _fake_message(
            chat1,
            user_id=77175845,
            mid="mandarin-1",
            text="🚨🍊 Мандариновый трафик! Выдача свежих абхазских мандаринов! Наш магазин: https://spam-shop.ru",
        )
        await controller.process_message(bot, mandarin_ad, timestamp_ms=1_016_000)
        bot.delete_message.assert_not_awaited()

        # 4. Команда /allow_post разрешает рекламный пост по фразе даже от другого аккаунта
        await controller.process_message(
            bot,
            _fake_message(EDITORIAL_ID, 300, "ec-allow-post", "/allow_post 7 абхазских мандаринов"),
            timestamp_ms=1_017_000,
        )
        mandarin_repost = _fake_message(
            chat2,
            user_id=88888,
            mid="mandarin-2",
            text="Выдача свежих абхазских мандаринов завтра! Подробнее: https://spam-shop.ru",
        )
        await controller.process_message(bot, mandarin_repost, timestamp_ms=1_018_000)
        bot.delete_message.assert_not_awaited()

        # 5. Пересылка рекламного поста в Редакцию генерирует кнопки adperm:user и adperm:post
        fwd_in_ed = _fake_message(EDITORIAL_ID, 300, "ed-fwd-1", text="")
        fwd_in_ed.link = SimpleNamespace(
            type=MessageLinkType.FORWARD,
            sender=SimpleNamespace(user_id=99901, first_name="Партнёр", is_bot=False),
            chat_id=chat1,
            message=SimpleNamespace(text="Оплаченный рекламный пост автошколы"),
        )
        await controller.process_message(bot, fwd_in_ed, timestamp_ms=1_020_000)
        fwd_kb = bot.send_message.call_args.kwargs["attachments"][0]
        fwd_payloads = [btn.payload for row in fwd_kb.payload.buttons for btn in row]
        assert "adperm:user:99901:7" in fwd_payloads
        post_btn_payload = next(p for p in fwd_payloads if p.startswith("adperm:post:") and p.endswith(":7"))

        cb_post = _fake_callback(EDITORIAL_ID, editor_id=300, payload=post_btn_payload)
        await controller.handle_callback(cb_post)
        cb_post.answer.assert_awaited_once()
        assert storage.matches_allowed_ad(chat1, "Оплаченный рекламный пост автошколы")

        # 6. В пульте работают ctrl:tog_mkt и ctrl:partners
        cb_mkt = _fake_callback(EDITORIAL_ID, editor_id=300, payload="ctrl:tog_mkt:0")
        cb_mkt.bot = bot
        await controller.handle_callback(cb_mkt)
        assert storage.get_policy(0).allow_marketplace_links is False

        cb_partners = _fake_callback(EDITORIAL_ID, editor_id=300, payload="ctrl:partners:0")
        cb_partners.bot = bot
        await controller.handle_callback(cb_partners)
        assert "Свои люди и оплаченная реклама" in cb_partners.answer.call_args.kwargs["new_text"]
    finally:
        storage.close()


@pytest.mark.asyncio
async def test_forwarded_ads_text_links_channel_and_images_are_blocked(tmp_path: Path):
    """Пересланные рекламные сообщения (текст/ссылки/фото внутри link.message) обязаны удаляться."""
    png = _make_test_png()
    phash = compute_phash(png)
    cfg = _make_config(tmp_path, openai_api_key="test-key")
    storage = ModerationStorage(cfg.database_path, cfg)

    fake_llm = SimpleNamespace(
        is_configured=True,
        classify=AsyncMock(
            return_value=ModerationDecision(
                is_violation=True,
                category="ad",
                reason="рекламный репост",
                matched_rule="llm_vision_ad",
                score=9,
            )
        ),
    )
    fake_media = SimpleNamespace(
        analyze=AsyncMock(return_value=ImageAnalysis(phash=phash, qr_texts=(), qr_urls=(), ocr_text=""))
    )
    controller = ModerationController(
        cfg, storage, FloodDetector(), llm_classifier=fake_llm, media_analyzer=fake_media
    )
    bot = _fake_bot(admin_ids=(500,), img_bytes=png)
    chat_id = -76203331680995

    try:
        # 1. Пересылка рекламы из канала (body.text=None, link.sender=None, текст и ссылка внутри link.message)
        fwd_channel_ad = _fake_message(chat_id, user_id=701, mid="fwd-ch-1", text="")
        fwd_channel_ad.body.text = None
        fwd_channel_ad.link = SimpleNamespace(
            type=MessageLinkType.FORWARD,
            sender=None,
            chat_id=-99999999,
            message=SimpleNamespace(
                mid="orig-1",
                text="Детейлинг центр! Скидка по промокоду AUTO20, подробнее: https://spam-detailing.ru",
                markup=[],
                attachments=[],
            ),
        )
        await controller.process_message(bot, fwd_channel_ad, timestamp_ms=2_000_000)
        bot.delete_message.assert_awaited_with(message_id="fwd-ch-1")
        inc1 = storage.get_incident(1)
        assert inc1 is not None
        assert "spam-detailing.ru" in inc1.text

        # 2. Пересылка коммерческой рекламы от обычного пользователя без ссылок (текст только в link.message)
        fwd_user_ad = _fake_message(chat_id, user_id=702, mid="fwd-usr-1", text="")
        fwd_user_ad.body.text = None
        fwd_user_ad.link = SimpleNamespace(
            type=MessageLinkType.FORWARD,
            sender=SimpleNamespace(user_id=888, first_name="Спамер", is_bot=False),
            chat_id=None,
            message=SimpleNamespace(
                mid="orig-2",
                text="Оказываем услуги автоподбор под ключ! Работаем 24/7, прайс-лист в ЛС.",
                markup=[],
                attachments=[],
            ),
        )
        await controller.process_message(bot, fwd_user_ad, timestamp_ms=2_005_000)
        bot.delete_message.assert_awaited_with(message_id="fwd-usr-1")

        # 3. Пересылка рекламного баннера (фото без текста лежит только в link.message.attachments)
        img_att = Image(
            type="image",
            payload={"photo_id": 555, "token": "tok", "url": "https://i.oneme.ru/fwd_banner.jpg"},
        )
        fwd_img_ad = _fake_message(chat_id, user_id=703, mid="fwd-img-1", text="")
        fwd_img_ad.body.text = None
        fwd_img_ad.link = SimpleNamespace(
            type=MessageLinkType.FORWARD,
            sender=None,
            chat_id=-88888888,
            message=SimpleNamespace(
                mid="orig-3",
                text=None,
                markup=[],
                attachments=[img_att],
            ),
        )
        await controller.process_message(bot, fwd_img_ad, timestamp_ms=2_010_000)
        bot.delete_message.assert_awaited_with(message_id="fwd-img-1")
        assert fake_llm.classify.await_count == 1
        passed_snap = fake_llm.classify.call_args.args[0]
        assert passed_snap.is_forward is True
        assert passed_snap.forward_from_bot_or_channel is True
        assert passed_snap.image_urls == ("https://i.oneme.ru/fwd_banner.jpg",)

        # 4. Пересылка обычного нерекламного сообщения НЕ удаляется
        fake_llm.classify.return_value = ModerationDecision(is_violation=False)
        fwd_ok = _fake_message(chat_id, user_id=704, mid="fwd-ok-1", text="Посмотрите, что пишут")
        fwd_ok.link = SimpleNamespace(
            type=MessageLinkType.FORWARD,
            sender=SimpleNamespace(user_id=889, first_name="Друг", is_bot=False),
            chat_id=chat_id,
            message=SimpleNamespace(
                mid="orig-4",
                text="На плотине ГЭС сегодня сильный гололёд, аккуратнее за рулём!",
                markup=[],
                attachments=[],
            ),
        )
        del_before = bot.delete_message.await_count
        await controller.process_message(bot, fwd_ok, timestamp_ms=2_015_000)
        assert bot.delete_message.await_count == del_before
    finally:
        storage.close()


def test_hard_spam_strike_counting_and_news_engagement_report(tmp_path: Path):
    import time

    cfg = AppConfig(
        token="t",
        news_source_channel_id=-100,
        news_target_chat_ids=(-200,),
        database_path=tmp_path / "eng_strikes.db",
        media_backup_dir=tmp_path / "media",
    )
    storage = ModerationStorage(cfg.database_path, cfg)
    try:
        # 1. Подсчёт страйков по жёстким правилам спама (спорные правила не считаются)
        storage.record_strike(-200, 777, "длинное", 24, rule="max_length")
        storage.record_strike(-200, 777, "ссылка", 24, rule="disallowed_link")
        storage.record_strike(-200, 777, "реклама 1", 24, rule="llm_text_ad")
        storage.record_strike(-200, 777, "реклама 2", 24, rule="llm_vision_ad")
        hard_rules = frozenset({"llm_text_ad", "llm_vision_ad", "hard_ad_pattern"})
        assert storage.count_strikes_by_rules(-200, 777, hard_rules, 24) == 2

        storage.record_strike(-200, 777, "реклама 3", 24, rule="hard_ad_pattern")
        assert storage.count_strikes_by_rules(-200, 777, hard_rules, 24) == 3

        # 2. Замер отклика на новости в окне 60 минут
        now = time.time()
        storage.upsert_channel_news_post(
            message_id="n-1",
            channel_id=-100,
            published_at=now - 1800,
            raw_text="Новый пост про пробки в Иркутске",
            clean_text="Новый пост про пробки в Иркутске",
            simhash="aaaaaaaaaaaaaaaa",
            has_media=False,
        )
        storage.record_news_delivery("n-1", -100, -200, now - 1200)
        assert storage.record_news_engagement_hit(-200, 11, now - 900) == 1
        assert storage.record_news_engagement_hit(-200, 11, now - 800) == 1
        assert storage.record_news_engagement_hit(-200, 22, now - 700) == 1

        report = storage.get_quality_report(days=7)
        eng = report["news_engagement"]
        assert eng["total_deliveries"] == 1
        assert eng["silent_count"] == 0
        assert eng["top_posts"][0]["replies"] == 3
        assert eng["top_posts"][0]["unique_users"] == 2
    finally:
        storage.close()

def test_global_whitelist_backup_and_auto_learn(tmp_path: Path):
    import sqlite3
    import time

    from bot.ml_engine import LocalMLEngine
    from bot.storage import DEFAULT_GLOBAL_WHITELIST_DOMAINS

    cfg = AppConfig(
        token="test-token",
        database_path=tmp_path / "auto6.db",
        media_backup_dir=tmp_path / "media",
    )
    storage = ModerationStorage(cfg.database_path, cfg)
    try:
        # 1. Общий белый список засеян на chat_id=0 и валидирует кривые домены
        wl = storage.list_whitelist_domains(-76169630317283)
        for dom in ("2gis.ru", "ircity.ru", "youtube.com", "docs.cntd.ru"):
            assert dom in DEFAULT_GLOBAL_WHITELIST_DOMAINS
            assert dom in wl
        assert not storage.add_whitelist_domain(0, "invalid domain")
        assert not storage.add_whitelist_domain(0, "bad..ru")
        assert storage.add_whitelist_domain(0, "example-global.ru")
        assert "example-global.ru" in storage.list_whitelist_domains(-999)

        # 2. Консистентный бэкап SQLite и ротация копий
        backup_dir = tmp_path / "backups"
        b1 = storage.backup_database(backup_dir, keep_last=2)
        assert b1 is not None and b1.is_file()
        chk = sqlite3.connect(str(b1))
        try:
            cnt = chk.execute("SELECT COUNT(*) FROM whitelist_domains").fetchone()[0]
            assert cnt >= len(DEFAULT_GLOBAL_WHITELIST_DOMAINS)
        finally:
            chk.close()

        # 3. Автоподтверждение старых pending-инцидентов только по безопасным правилам
        now = time.time()
        old_ts = now - 50 * 3600
        id_safe = storage.create_incident(
            chat_id=-200,
            chat_title="Test",
            user_id=10,
            user_name="Spam",
            username="spam",
            original_message_id="m-safe",
            text="Баннер автосервиса со скидкой 50%",
            attachment_texts="",
            markup_urls=(),
            media_paths=(),
            category="ad",
            matched_rule="llm_vision_ad",
            reason="реклама на фото",
            image_phashes=("0123456789abcdef",),
        )
        id_unsafe = storage.create_incident(
            chat_id=-200,
            chat_title="Test",
            user_id=11,
            user_name="User",
            username="user",
            original_message_id="m-unsafe",
            text="Ссылка на новость",
            attachment_texts="",
            markup_urls=(),
            media_paths=(),
            category="ad",
            matched_rule="disallowed_link",
            reason="ссылка",
        )
        id_recent = storage.create_incident(
            chat_id=-200,
            chat_title="Test",
            user_id=12,
            user_name="New",
            username="new",
            original_message_id="m-recent",
            text="Свежая реклама на баннере",
            attachment_texts="",
            markup_urls=(),
            media_paths=(),
            category="ad",
            matched_rule="llm_vision_ad",
            reason="реклама на фото",
        )
        with storage._lock, storage._conn:
            storage._conn.execute(
                "UPDATE deleted_incidents SET created_at = ? WHERE id IN (?, ?)",
                (old_ts, id_safe, id_unsafe),
            )
            storage._conn.execute(
                "UPDATE deleted_incidents SET created_at = ? WHERE id = ?",
                (now - 3600, id_recent),
            )

        confirmed = storage.auto_confirm_pending_incidents(min_age_hours=48.0, limit=10)
        assert confirmed == 1
        assert storage.get_incident(id_safe).status == "auto_confirmed"  # type: ignore[union-attr]
        assert storage.get_incident(id_unsafe).status == "pending"  # type: ignore[union-attr]
        assert storage.get_incident(id_recent).status == "pending"  # type: ignore[union-attr]

        # Автоподтверждённые примеры не искажают человеческую статистику FPR
        report = storage.get_quality_report(days=7)
        assert report["fb_total"] == 0

        # И корректно скармливаются в локальный ML с reviewer_id=0
        all_fb = storage.get_all_feedback_examples(limit=50)
        assert any(ex.reviewer_id == 0 and ex.incident_id == id_safe for ex in all_fb)
        engine = LocalMLEngine()
        engine.fit(all_fb)
    finally:
        storage.close()

def test_editorial_ui_human_labels_and_keyboard_layout():
    from bot.handlers import format_incident_card, format_quality_report
    from bot.storage import DeletedIncident

    kb = build_editorial_keyboard(42, chat_id=-76203331680995, domain_to_whitelist="example.ru")
    row1 = kb.payload.buttons[0]
    assert [b.text for b in row1] == ["✅ Спам", "↩️ Вернуть"]
    assert [b.payload for b in row1] == ["mod:right:42", "mod:restore:42"]

    inc = DeletedIncident(
        id=42,
        created_at=1_700_000_000.0,
        chat_id=-76203331680995,
        chat_title="Автомобилисты | Иркутск",
        user_id=99,
        user_name="Тест",
        username="test_user",
        original_message_id="m-42",
        text="Реклама сервиса",
        attachment_texts="",
        markup_urls=(),
        media_paths=(),
        category="ad",
        matched_rule="llm_text_ad",
        reason="коммерческое предложение",
        editorial_message_id=None,
        status="pending",
        reviewed_by=None,
        image_phashes=(),
        ocr_text="",
    )
    card = format_incident_card(inc)
    assert "реклама в тексте (ИИ)" in card
    assert "[ad/llm_text_ad]" not in card
    assert "-76203331680995" not in card

    rep_txt = format_quality_report(
        {
            "days": 7,
            "deletions_total": 10,
            "deletions_ad": 8,
            "deletions_flood": 2,
            "kicks": 1,
            "top_rules": [("llm_text_ad", 5)],
            "fb_total": 4,
            "fb_block": 3,
            "fb_allow": 1,
            "precision": 0.75,
            "fpr": 0.25,
            "fp_by_rule": [("disallowed_link", 1)],
            "llm_total": 10,
            "llm_cache_hits": 2,
            "llm_cache_rate": 0.2,
            "llm_avg_latency_ms": 500,
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "vision_calls": 2,
            "cas_count": 5,
            "phash_count": 12,
        }
    )
    assert "реклама в тексте (ИИ): 5" in rep_txt
    assert "внешняя ссылка: 1" in rep_txt
    assert "Local CAS" not in rep_txt
def test_dtp38_competitor_hard_block(tmp_path: Path):
    """Канал-конкурент «ДТП 38» блокируется жёстко в тексте, обходах и скрытых ссылках."""
    from bot.ad_filter import MessageSnapshot, check_ad
    from bot.config import ChatPolicy

    policy = ChatPolicy(
        chat_id=-76203331680995,
        allow_private_ads=True,
        block_links=False,
    )

    blocked_cases = [
        MessageSnapshot(
            chat_id=policy.chat_id,
            user_id=10,
            message_id="dtp-1",
            text="🛑 ДТП перед переездом в Шерагуле\nНа трассе Р-255 «Сибирь»\nПодписаться на ДТП 38",
        ),
        MessageSnapshot(chat_id=policy.chat_id, user_id=10, message_id="dtp-2", text="Смотри тут дтп38"),
        MessageSnapshot(chat_id=policy.chat_id, user_id=10, message_id="dtp-3", text="канал dtp38"),
        MessageSnapshot(chat_id=policy.chat_id, user_id=10, message_id="dtp-4", text="канал dtp_38"),
        MessageSnapshot(chat_id=policy.chat_id, user_id=10, message_id="dtp-5", text="канал dтп 38"),
        MessageSnapshot(
            chat_id=policy.chat_id,
            user_id=10,
            message_id="dtp-6",
            text="Смотрите видео",
            markup_urls=("https://max.ru/dtp38",),
        ),
    ]
    for snap in blocked_cases:
        decision = check_ad(snap, policy)
        assert decision.is_violation is True, f"Ожидалась блокировка для: {snap}"
        assert decision.matched_rule == "competitor_channel", f"Неверное правило для {snap}: {decision}"

    clean_snap = MessageSnapshot(
        chat_id=policy.chat_id,
        user_id=10,
        message_id="dtp-clean",
        text="ДТП перед переездом в Шерагуле на трассе Р-255",
    )
    assert check_ad(clean_snap, policy).is_violation is False
