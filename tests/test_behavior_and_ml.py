"""Тесты поведенческого анализа (кросс-чат, песочница, анти-рейд), нечёткого флуда и локального ML/RAG."""

from pathlib import Path

from bot.ad_filter import MessageSnapshot
from bot.behavior import BehaviorEngine
from bot.config import AppConfig, ChatPolicy
from bot.flood_filter import FloodDetector
from bot.ml_engine import LocalMLEngine
from bot.storage import FeedbackExample, ModerationStorage


def _cfg(tmp_path: Path) -> AppConfig:
    return AppConfig(
        token="t",
        database_path=tmp_path / "behav.db",
        media_backup_dir=tmp_path / "media",
    )


def test_cross_chat_correlation_catches_spam_across_chats(tmp_path: Path):
    cfg = _cfg(tmp_path)
    storage = ModerationStorage(cfg.database_path, cfg)
    behavior = BehaviorEngine(storage)
    policy = ChatPolicy(chat_id=0, cross_chat_threshold=2, cross_chat_window_seconds=900)

    try:
        m1 = MessageSnapshot(
            chat_id=-101,
            user_id=10,
            message_id="m1",
            text="Делаем полировку кузова и химчистку салона недорого, звоните!",
            timestamp=1000.0,
        )
        res1 = behavior.check_cross_chat(m1, policy, phones=("79991112233",), phashes=("ff00ff00ff00ff00",))
        assert not res1.is_violation

        # Другой пользователь в другом чате с тем же номером / картинкой / похожим текстом
        m2 = MessageSnapshot(
            chat_id=-102,
            user_id=11,
            message_id="m2",
            text="Делаем полировку кузова и химчистку салона недорого, пишите!",
            timestamp=1020.0,
        )
        res2 = behavior.check_cross_chat(m2, policy, phones=("79991112233",), phashes=("ff00ff00ff00ff00",))
        assert res2.is_violation
        assert res2.matched_rule == "cross_chat_spam"
    finally:
        storage.close()


def test_newcomer_sandbox_and_anti_raid_burst(tmp_path: Path):
    cfg = _cfg(tmp_path)
    storage = ModerationStorage(cfg.database_path, cfg)
    behavior = BehaviorEngine(storage)
    policy = ChatPolicy(
        chat_id=-101,
        sandbox_hours=24,
        sandbox_messages=2,
        raid_join_threshold=3,
        raid_window_seconds=15,
        raid_duration_seconds=300,
    )

    try:
        assert not behavior.on_user_joined(-101, 1, policy, now=100.0)
        assert behavior.is_in_sandbox(-101, 1, policy, now=110.0)
        behavior.mark_clean_message(-101, 1)
        assert behavior.is_in_sandbox(-101, 1, policy, now=120.0)
        behavior.mark_clean_message(-101, 1)
        assert not behavior.is_in_sandbox(-101, 1, policy, now=130.0)

        # Всплеск вступлений -> срабатывает анти-рейд
        assert not behavior.on_user_joined(-101, 2, policy, now=105.0)
        assert behavior.on_user_joined(-101, 3, policy, now=108.0)
        assert behavior.is_raid_active(-101, now=110.0)
    finally:
        storage.close()


def test_fuzzy_flood_duplicate_detection():
    detector = FloodDetector()
    policy = ChatPolicy(chat_id=1, flood_max_messages=10, duplicate_limit=3, fuzzy_dup_ratio=85)

    msgs = [
        "Продам запчасти срочно, номер 111",
        "Продам запчасти срочно, номер 222",
        "Продам запчасти срочно, номер 333",
    ]
    for i, text in enumerate(msgs[:2]):
        res = detector.check_flood(
            MessageSnapshot(chat_id=1, user_id=5, message_id=f"f{i}", text=text, timestamp=10.0 + i),
            policy,
        )
        assert not res.is_violation

    res3 = detector.check_flood(
        MessageSnapshot(chat_id=1, user_id=5, message_id="f2", text=msgs[2], timestamp=12.0),
        policy,
    )
    assert res3.is_violation
    assert res3.matched_rule == "fuzzy_duplicate"


def test_local_ml_engine_and_rag_retrieval():
    examples = [
        FeedbackExample(
            id=1,
            incident_id=1,
            chat_id=1,
            label="allow",
            text="Продам свой багажник на крышу Thule б/у, остался после продажи авто",
            norm_text="продам свой багажник на крышу thule б/у, остался после продажи авто",
            has_image=False,
            rule="llm_text_ad",
            reason="",
            reviewer_id=1,
            created_at=1.0,
        ),
        FeedbackExample(
            id=2,
            incident_id=2,
            chat_id=1,
            label="block",
            text="Автоподбор под ключ по всей области! Скидка 15% по промокоду",
            norm_text="автоподбор под ключ по всей области! скидка 15% по промокоду",
            has_image=False,
            rule="llm_text_ad",
            reason="",
            reviewer_id=1,
            created_at=2.0,
        ),
    ]

    ml = LocalMLEngine()
    ml.fit(examples)

    p_priv = ml.predict_spam_probability("Продам свои зимние шины б/у, лежат в гараже")
    p_comm = ml.predict_spam_probability("Автоподбор под ключ, скидка по промокоду, звоните 24/7")
    assert p_comm > p_priv

    similar = ml.retrieve_similar_examples("Нужен автоподбор под ключ по области", top_k=1)
    assert len(similar) == 1
    assert similar[0].incident_id == 2

    fuzzy_hit = ml.match_fuzzy_feedback(
        "продам свой багажник на крышу thule б/у, остался после продажи машины",
        examples,
        min_ratio=85,
    )
    assert fuzzy_hit == "allow"
