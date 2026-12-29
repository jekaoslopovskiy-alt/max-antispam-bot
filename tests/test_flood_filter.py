"""Тесты детектора флуда."""

from bot.ad_filter import MessageSnapshot
from bot.config import ChatPolicy
from bot.flood_filter import FloodDetector


def _policy(**kwargs) -> ChatPolicy:
    return ChatPolicy(chat_id=200, **kwargs)


def test_rate_limit_triggers_on_burst():
    detector = FloodDetector()
    policy = _policy(flood_max_messages=3, flood_window_seconds=10)

    for i in range(3):
        res = detector.check_flood(
            MessageSnapshot(chat_id=200, user_id=7, message_id=f"m{i}", text=f"сообщение {i}", timestamp=100.0 + i),
            policy,
        )
        assert not res.is_violation

    res4 = detector.check_flood(
        MessageSnapshot(chat_id=200, user_id=7, message_id="m4", text="сообщение 4", timestamp=103.0),
        policy,
    )
    assert res4.is_violation
    assert res4.matched_rule == "rate_limit"


def test_duplicate_messages_trigger():
    detector = FloodDetector()
    policy = _policy(flood_max_messages=10, duplicate_limit=3, duplicate_window_seconds=60)

    for i in range(2):
        res = detector.check_flood(
            MessageSnapshot(chat_id=200, user_id=8, message_id=f"d{i}", text="Куплю гараж!", timestamp=10.0 + i * 5),
            policy,
        )
        assert not res.is_violation

    res3 = detector.check_flood(
        MessageSnapshot(chat_id=200, user_id=8, message_id="d3", text="куплю   гараж!", timestamp=25.0),
        policy,
    )
    assert res3.is_violation
    assert res3.matched_rule == "duplicate_text"


def test_caps_repeated_chars_and_length():
    detector = FloodDetector()
    policy = _policy(max_message_length=50, max_caps_ratio=0.75)

    res_len = detector.check_flood(
        MessageSnapshot(chat_id=200, user_id=9, message_id="l1", text="a" * 51, timestamp=1.0),
        policy,
    )
    assert res_len.is_violation
    assert res_len.matched_rule == "max_length"

    res_rep = detector.check_flood(
        MessageSnapshot(chat_id=200, user_id=10, message_id="r1", text="привет!!!!!!!!!!!!!!!", timestamp=1.0),
        policy,
    )
    assert res_rep.is_violation
    assert res_rep.matched_rule == "repeated_chars"

    # Короткий эмоциональный пост с эмодзи и знаками (< 45 букв) не должен блокироваться
    res_short_caps = detector.check_flood(
        MessageSnapshot(
            chat_id=200,
            user_id=11,
            message_id="c0",
            text="😭😭😭😭😭СТОООП ПОИСК‼‼‼‼‼ ГОСПАДИ😭😭😭НАШЛИИИ‼‼‼‼",
            timestamp=1.0,
        ),
        policy,
    )
    assert not res_short_caps.is_violation

    # Длинное сообщение капсом (>= 45 букв) должно блокироваться
    caps_policy = _policy(max_message_length=200, max_caps_ratio=0.75)
    res_caps = detector.check_flood(
        MessageSnapshot(
            chat_id=200,
            user_id=11,
            message_id="c1",
            text="СРОЧНО ПОСМОТРИТЕ СЮДА ВСЕ УЧАСТНИКИ НАШЕГО АВТОЧАТА ПРЯМО СЕЙЧАС ВАЖНО",
            timestamp=2.0,
        ),
        caps_policy,
    )
    assert res_caps.is_violation
    assert res_caps.matched_rule == "caps_flood"


def test_media_sticker_burst_triggers():
    detector = FloodDetector()
    policy = _policy(flood_max_messages=5, flood_window_seconds=10)
    # media_limit = max(3, 5 - 1) = 4, поэтому 5-й стикер должен сработать
    for i in range(4):
        res = detector.check_flood(
            MessageSnapshot(
                chat_id=200,
                user_id=12,
                message_id=f"s{i}",
                text="",
                attachment_types=("sticker",),
                timestamp=50.0 + i * 0.5,
            ),
            policy,
        )
        assert not res.is_violation

    res5 = detector.check_flood(
        MessageSnapshot(
            chat_id=200,
            user_id=12,
            message_id="s5",
            text="",
            attachment_types=("sticker",),
            timestamp=52.5,
        ),
        policy,
    )
    assert res5.is_violation
    assert res5.matched_rule == "media_burst"
