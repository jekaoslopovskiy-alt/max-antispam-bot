"""Тесты тематического отбора новостей по городам (Иркутск/Ангарск/Шелехов), лимита 0..2/день и фильтра дайджестов."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from maxapi.enums.chat_type import ChatType
from maxapi.enums.message_link_type import MessageLinkType

from bot.config import AppConfig
from bot.flood_filter import FloodDetector
from bot.handlers import ModerationController, register_handlers
from bot.news_forwarder import (
    CITY_ANGARSK,
    CITY_IRKUTSK,
    CITY_SHELEKHOV,
    DIGEST_EVENING_TRAFFIC,
    DIGEST_FUEL,
    DIGEST_NONE,
    DIGEST_OTHER,
    NewsForwarder,
    classify_digest_kind,
    evaluate_news_heuristic,
    infer_chat_city,
    is_within_active_hours,
    strip_channel_footer,
)
from bot.storage import ModerationStorage

SOURCE_CHANNEL_ID = -81675731551554
CHAT_ANGARSK = -76169630317283
CHAT_SHELEKHOV = -76241528224483
CHAT_IRKUTSK = -76203331680995
EDITORIAL_ID = -81608972256578

CHAT_TOPICS = {
    CHAT_ANGARSK: CITY_ANGARSK,
    CHAT_SHELEKHOV: CITY_SHELEKHOV,
    CHAT_IRKUTSK: CITY_IRKUTSK,
}


def _make_mock_llm_session(status: int, verdict: dict) -> MagicMock:
    body = {
        "choices": [{"message": {"content": json.dumps(verdict, ensure_ascii=False)}}],
        "usage": {"prompt_tokens": 180, "completion_tokens": 35},
    }
    resp = MagicMock()
    resp.status = status
    resp.text = AsyncMock(return_value=json.dumps(body, ensure_ascii=False))

    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=resp)
    cm.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.closed = False
    session.post = MagicMock(return_value=cm)
    session.close = AsyncMock()
    return session


def _channel_msg(mid: str, text: str, ts_sec: float, *, has_image: bool = True) -> SimpleNamespace:
    atts = [SimpleNamespace(type="image")] if has_image else []
    return SimpleNamespace(
        sender=None,
        timestamp=int(ts_sec * 1000),
        recipient=SimpleNamespace(chat_id=SOURCE_CHANNEL_ID, chat_type=ChatType.CHANNEL),
        body=SimpleNamespace(mid=mid, text=text, markup=[], attachments=atts),
        link=None,
    )


def _editorial_msg(mid: str, text: str) -> SimpleNamespace:
    return SimpleNamespace(
        sender=SimpleNamespace(
            user_id=300,
            first_name="Евгений",
            last_name="",
            username="editor",
            is_bot=False,
        ),
        recipient=SimpleNamespace(chat_id=EDITORIAL_ID, chat_type=ChatType.CHAT),
        body=SimpleNamespace(mid=mid, text=text, markup=[], attachments=[]),
        link=None,
    )


def test_infer_chat_city_and_strip_footer():
    assert infer_chat_city("Автомобилисты | Иркутск") == CITY_IRKUTSK
    assert infer_chat_city("Автомобилисты | Ангарск") == CITY_ANGARSK
    assert infer_chat_city("Автомобилисты | Шелехов") == CITY_SHELEKHOV
    assert infer_chat_city("Автомобилисты | Иркутская область") is None

    raw_red_light = (
        "🚦 Проезд на красный: напоминание о штрафе\n\n"
        "Проезд на запрещающий сигнал светофора — одно из самых опасных нарушений. "
        "Штраф за него составляет 1000 рублей (ст. 12.12 КоАП РФ).\n\n"
        "#АвтоНовости #ПДД #Законы #Штрафы\n\n"
        "🚗 Автомобилисты | Иркутск | Подписаться в MAX"
    )
    cleaned = strip_channel_footer(raw_red_light)
    assert "Автомобилисты | Иркутск" not in cleaned
    assert "#АвтоНовости" not in cleaned

    ev = evaluate_news_heuristic(cleaned, raw_text=raw_red_light)
    assert ev.target_cities == ()
    assert ev.is_eligible(0.65) is False


def test_digest_classification_rules():
    # 1. Утренний дайджест — ЗАПРЕЩЁН
    morning = (
        "🌅 УТРО НА КОЛЁСАХ | ИРКУТСКАЯ ОБЛАСТЬ — 28.11.2026\n\n"
        "🚦 Пробки: 0 из 10 баллов (На дорогах свободно)\n"
        "🌉 Мосты и плотина: Академический и Глазковский свободно.\n\n"
        "#УтроИркутск #Пробки38 #НаКолёсах38 #Дороги38\n\n"
        "🚗 Автомобилисты | Подписаться"
    )
    assert classify_digest_kind(morning) == DIGEST_OTHER
    ev_m = evaluate_news_heuristic(strip_channel_footer(morning), raw_text=morning)
    assert ev_m.digest_type == DIGEST_OTHER
    assert ev_m.target_cities == ()
    assert ev_m.is_eligible(0.65) is False

    # 2. Обеденный дайджест — ЗАПРЕЩЁН
    noon = (
        "🚦 ПРОБКИ И ТРАФИК: 4 из 10 баллов — местами затруднения.\n\n"
        "🏙 Центр: Карла Маркса, Ленина — движение плотное.\n"
        "🌉 Мосты: обеденный спад трафика.\n\n"
        "#ОбедИркутск #Пробки38 #НаКолёсах38 #Дороги38\n\n"
        "🚗 Автомобилисты | Подписаться"
    )
    assert classify_digest_kind(noon) == DIGEST_OTHER
    ev_n = evaluate_news_heuristic(strip_channel_footer(noon), raw_text=noon)
    assert ev_n.digest_type == DIGEST_OTHER
    assert ev_n.is_eligible(0.65) is False

    # 3. Ночной / Итоги дня дайджест — ЗАПРЕЩЁН
    night = (
        "🌙 ИТОГИ ДНЯ НА ДОРОГАХ | ИРКУТСКАЯ ОБЛАСТЬ — 27.11.2026\n\n"
        "Вечерний час пик официально закрыт — пробки рассосались, город выдохнул.\n\n"
        "#ИтогиДня38 #ДорогиИркутск #НаКолёсах38\n\n"
        "🚗 Автомобилисты | Подписаться"
    )
    assert classify_digest_kind(night) == DIGEST_OTHER
    ev_night = evaluate_news_heuristic(strip_channel_footer(night), raw_text=night)
    assert ev_night.digest_type == DIGEST_OTHER
    assert ev_night.is_eligible(0.65) is False

    # 4. Произвольный другой дайджест — ЗАПРЕЩЁН
    weekly = "📋 Дайджест новостей недели в Иркутске: собрали главные события на дорогах."
    assert classify_digest_kind(weekly) == DIGEST_OTHER
    assert evaluate_news_heuristic(weekly, raw_text=weekly).is_eligible(0.65) is False

    # 5. Вечерний дайджест (с пробками) — РАЗРЕШЁН ТОЛЬКО ДЛЯ ИРКУТСКА (несмотря на упоминание выезда в Ангарск!)
    evening = (
        "🚦 ПРОБКИ И ТРАФИК: 8 из 10 баллов — многокилометровые пробки.\n\n"
        "🌉 Мосты и плотина: Глазковский и Академический мосты стоят.\n"
        "⭕ Выезды из центра: Трактовая на выезд в Ново-Ленино и Ангарск стоит. Култукский тракт — плотно.\n\n"
        "#Пробки38 #ВечерИркутск #НаКолёсах38 #Дороги38\n\n"
        "🚗 Автомобилисты | Подписаться"
    )
    assert classify_digest_kind(evening) == DIGEST_EVENING_TRAFFIC
    ev_eve = evaluate_news_heuristic(strip_channel_footer(evening), raw_text=evening)
    assert ev_eve.digest_type == DIGEST_EVENING_TRAFFIC
    assert ev_eve.target_cities == (CITY_IRKUTSK,)
    assert ev_eve.is_eligible(0.65) is True

    # 6. Топливный дайджест — РАЗРЕШЁН ДЛЯ ВСЕХ ТРЁХ ГОРОДОВ
    fuel = (
        "На этот раз подорожали АИ-92, АИ-95 и дизельное топливо на заправках Иркутской области.\n\n"
        "Роснефть АИ-92: 68,10 рубля (+0,30 руб.), КрайсНефть АИ-95: 73,40 рубля (+0,30 руб.), БРК: 69,70.\n\n"
        "#Топливо #ЦеныНаБензин #АЗС38 #НаКолёсах\n\n"
        "🚗 На колёсах | Подписаться в MAX"
    )
    assert classify_digest_kind(fuel) == DIGEST_FUEL
    ev_fuel = evaluate_news_heuristic(strip_channel_footer(fuel), raw_text=fuel)
    assert ev_fuel.digest_type == DIGEST_FUEL
    assert set(ev_fuel.target_cities) == {CITY_IRKUTSK, CITY_ANGARSK, CITY_SHELEKHOV}
    assert ev_fuel.is_eligible(0.65) is True


def test_city_specific_heuristic_filtering():
    # Иркутск (включая пост с #Иркутск и перекрёстком улиц)
    irk_post = (
        "🚨 ДТП на перекрёстке Советская — Ядринцева\n"
        "Проезд затруднён, на месте работает снегоуборочная техника.\n\n"
        "#НаКолёсах38 #Иркутск #ДТП38 #Дороги38\n"
        "🚗 Автомобилисты | Подписаться"
    )
    ev_irk = evaluate_news_heuristic(strip_channel_footer(irk_post), raw_text=irk_post)
    assert ev_irk.target_cities == (CITY_IRKUTSK,)
    assert ev_irk.digest_type == DIGEST_NONE
    assert ev_irk.is_eligible(0.65) is True

    # Ангарск — только Ангарск
    ang_post = "🚨 Пьяный водитель без прав устроил ДТП в Ангарске на улице Чайковского рано утром."
    ev_ang = evaluate_news_heuristic(ang_post, raw_text=ang_post)
    assert ev_ang.target_cities == (CITY_ANGARSK,)
    assert ev_ang.is_eligible(0.65) is True

    # Шелехов — только Шелехов
    shel_post = "❄️ В Шелехове из-за сильного снегопада и гололёда перекрыли движение на объездной."
    ev_shel = evaluate_news_heuristic(shel_post, raw_text=shel_post)
    assert ev_shel.target_cities == (CITY_SHELEKHOV,)
    assert ev_shel.is_eligible(0.65) is True

    # Другие города Иркутской области (Свирск, Новая Игирма, Зима) — отклоняются!
    for other_town_post in (
        "🚨 В Свирске ищут водителя, сбившего пешехода на «зебре».\n#НаКолёсах38 #ИркутскаяОбласть #ДТП38",
        "🚨 Пьяный водитель без прав устроил ДТП в Новой Игирме.\n#НаКолёсах38 #ИркутскаяОбласть #ДТП38",
        "🚔 Хотели доехать до Зимы — доехали до суда. Заларинский район, пос. Тыреть-1.\n#ИркутскаяОбласть",
    ):
        ev_other = evaluate_news_heuristic(strip_channel_footer(other_town_post), raw_text=other_town_post)
        assert ev_other.target_cities == ()
        assert ev_other.is_eligible(0.65) is False

    # Реклама — отклоняется
    ad_post = "В Иркутске открылся новый детейлинг! Скидка 20% по промокоду IRK38. Реклама ООО АвтоБлеск erid: 2VtzqX"
    ev_ad = evaluate_news_heuristic(ad_post, raw_text=ad_post)
    assert ev_ad.is_ad is True
    assert ev_ad.is_eligible(0.65) is False


def test_active_hours_window():
    assert is_within_active_hours(datetime(2026, 11, 26, 9, 0), 9, 22) is True
    assert is_within_active_hours(datetime(2026, 11, 26, 21, 59), 9, 22) is True
    assert is_within_active_hours(datetime(2026, 11, 26, 22, 0), 9, 22) is False
    assert is_within_active_hours(datetime(2026, 11, 26, 3, 30), 9, 22) is False


@pytest.mark.asyncio
async def test_llm_news_evaluation_enforces_city_and_digest_invariants(tmp_path: Path):
    cfg = AppConfig(
        token="t",
        openai_api_key="sk-test",
        news_source_channel_id=SOURCE_CHANNEL_ID,
        news_target_chat_ids=(CHAT_ANGARSK, CHAT_SHELEKHOV, CHAT_IRKUTSK),
        news_chat_topics=CHAT_TOPICS,
        database_path=tmp_path / "news_llm.db",
    )
    storage = ModerationStorage(cfg.database_path, cfg)
    fwd = NewsForwarder(cfg, storage)

    try:
        # 1. Даже если LLM ошибочно добавит angarsk к вечернему дайджесту пробок — инвариант оставит ТОЛЬКО irkutsk
        evening_raw = (
            "🚦 ПРОБКИ И ТРАФИК: 8 из 10 баллов.\n"
            "Трактовая на выезд в Ангарск стоит.\n\n"
            "#Пробки38 #ВечерИркутск"
        )
        fwd._session = _make_mock_llm_session(
            200,
            {
                "cities": ["irkutsk", "angarsk"],
                "digest_type": "evening_traffic",
                "is_ad": False,
                "interest_score": 0.9,
                "reason": "вечерние пробки 8 баллов",
            },
        )
        ev_eve = await fwd.evaluate_post_text(
            strip_channel_footer(evening_raw),
            SOURCE_CHANNEL_ID,
            raw_text=evening_raw,
        )
        assert ev_eve.source == "llm"
        assert ev_eve.digest_type == DIGEST_EVENING_TRAFFIC
        assert ev_eve.target_cities == (CITY_IRKUTSK,)

        # 2. Утренний/обеденный дайджест отсекается локально БЕЗ обращения к LLM
        noon_raw = "🚦 ПРОБКИ И ТРАФИК: 4 из 10 баллов.\nОбеденный спад трафика.\n#ОбедИркутск #Пробки38"
        fwd._session.post.reset_mock()
        ev_noon = await fwd.evaluate_post_text(
            strip_channel_footer(noon_raw),
            SOURCE_CHANNEL_ID,
            raw_text=noon_raw,
        )
        assert ev_noon.source == "local"
        assert ev_noon.digest_type == DIGEST_OTHER
        assert ev_noon.target_cities == ()
        fwd._session.post.assert_not_called()

        # 3. При ошибке API срабатывает эвристический fallback с корректным городом
        fwd._session = _make_mock_llm_session(502, {})
        ev_fb = await fwd.evaluate_post_text(
            "В Шелехове установили новые камеры фиксации нарушений и перекрыли полосу из-за ДТП.",
            SOURCE_CHANNEL_ID,
        )
        assert ev_fb.source == "heuristic"
        assert ev_fb.target_cities == (CITY_SHELEKHOV,)
        assert ev_fb.interest_score >= 0.75
    finally:
        await fwd.close()
        storage.close()


@pytest.mark.asyncio
async def test_per_city_routing_max_two_per_day_zero_when_empty_and_digests(tmp_path: Path):
    """Проверяет: тематику по городам, лимит 2/день на группу, 0 пересылок при отсутствии новостей и правила дайджестов."""
    cfg = AppConfig(
        token="t",
        news_enabled=True,
        news_source_channel_id=SOURCE_CHANNEL_ID,
        news_target_chat_ids=(CHAT_ANGARSK, CHAT_SHELEKHOV, CHAT_IRKUTSK),
        news_chat_topics=CHAT_TOPICS,
        news_daily_limit=2,
        news_interval_minutes=180,
        news_interval_jitter_minutes=30,
        news_active_hours_start=9,
        news_active_hours_end=22,
        news_min_post_age_minutes=3,
        news_min_interest_score=0.65,
        database_path=tmp_path / "sched_city.db",
    )
    storage = ModerationStorage(cfg.database_path, cfg)
    fwd = NewsForwarder(cfg, storage, rng=random.Random(42))

    base_dt = datetime(2026, 11, 26, 10, 0, 0)
    t_10_00 = base_dt.timestamp()

    posts_by_mid = {
        # 3 новости про Иркутск (включая вечерний дайджест с пробками)
        "m-irk-1": _channel_msg(
            "m-irk-1",
            "📹 В Иркутске установили 211 новых камер видеонаблюдения и перекрыли путепровод на ул. Трактовая.",
            t_10_00 - 1000,
        ),
        "m-irk-evening": _channel_msg(
            "m-irk-evening",
            "🚦 ПРОБКИ И ТРАФИК: 8 из 10 баллов — многокилометровые пробки.\n"
            "Глазковский мост и выезд в Ангарск стоят.\n#Пробки38 #ВечерИркутск",
            t_10_00 - 950,
        ),
        "m-irk-3": _channel_msg(
            "m-irk-3",
            "🧊 Иркутск превратился в каток: гололёд и сильный снегопад, водители жалуются на дороги.",
            t_10_00 - 900,
        ),
        # 1 новость про Ангарск
        "m-ang-1": _channel_msg(
            "m-ang-1",
            "🚨 Пьяный водитель без прав устроил крупное ДТП в Ангарске на улице Чайковского.",
            t_10_00 - 850,
        ),
        # 0 новостей про Шелехов! (Шелехов должен получить 0 пересылок)
        # Запрещённые дайджесты и новость другого города области (Свирск)
        "m-morning": _channel_msg(
            "m-morning",
            "🌅 УТРО НА КОЛЁСАХ | ИРКУТСКАЯ ОБЛАСТЬ\nПробки 1 из 10 баллов.\n#УтроИркутск #Пробки38",
            t_10_00 - 800,
        ),
        "m-noon": _channel_msg(
            "m-noon",
            "🚦 ПРОБКИ И ТРАФИК: 4 из 10 баллов — обеденный спад трафика.\n#ОбедИркутск #Пробки38",
            t_10_00 - 750,
        ),
        "m-night": _channel_msg(
            "m-night",
            "🌙 ИТОГИ ДНЯ НА ДОРОГАХ | ИРКУТСКАЯ ОБЛАСТЬ\nВечерний час пик официально закрыт.\n#ИтогиДня38",
            t_10_00 - 700,
        ),
        "m-svirsk": _channel_msg(
            "m-svirsk",
            "🚨 В Свирске пьяный водитель сбил пешехода и скрылся, полиция ищет очевидцев.\n#ИркутскаяОбласть #ДТП38",
            t_10_00 - 650,
        ),
    }

    async def _fake_get_messages(*, chat_id=None, message_ids=None, count=50):
        if chat_id is not None:
            return SimpleNamespace(messages=list(posts_by_mid.values()))
        if message_ids:
            return SimpleNamespace(messages=[posts_by_mid[m] for m in message_ids if m in posts_by_mid])
        return SimpleNamespace(messages=[])

    bot = SimpleNamespace(
        get_messages=AsyncMock(side_effect=_fake_get_messages),
        send_message=AsyncMock(return_value=SimpleNamespace()),
    )

    try:
        # 1. В 10:00: Иркутск получает 1-ю иркутскую новость, Ангарск — ангарскую, Шелехов — 0!
        sent1 = await fwd.run_tick(bot, sync_channel=True, now_ts=t_10_00)
        by_chat1 = {item.chat_id: item.post.message_id for item in sent1}
        assert set(by_chat1.keys()) == {CHAT_IRKUTSK, CHAT_ANGARSK}
        assert by_chat1[CHAT_ANGARSK] == "m-ang-1"
        assert by_chat1[CHAT_IRKUTSK] in {"m-irk-1", "m-irk-evening", "m-irk-3"}
        assert CHAT_SHELEKHOV not in by_chat1
        for call in bot.send_message.call_args_list:
            assert call.kwargs.get("text") is None
            assert call.kwargs["link"].type == MessageLinkType.FORWARD

        # Запрещённые дайджесты и Свирск отклонены
        for bad_mid in ("m-morning", "m-noon", "m-night", "m-svirsk"):
            assert storage.get_channel_news_post(bad_mid).status == "rejected"

        # 2. Через 1 час — слишком рано для Иркутска и Ангарска, а для Шелехова всё ещё нет новостей -> 0 пересылок
        assert await fwd.run_tick(bot, sync_channel=False, now_ts=t_10_00 + 3600) == []

        # 3. В 13:40 (между утренним 09-13 и вечерним 16-21 слотами) ничего не пересылается
        t_13_40 = datetime(2026, 11, 26, 13, 40, 0).timestamp()
        assert await fwd.run_tick(bot, sync_channel=False, now_ts=t_13_40) == []

        # 4. В 16:30 (вечерний слот 16-21): Иркутск получает 2-ю новость (достиг лимита 2/2).
        # Ангарск и Шелехов не получают ничего (их посты старше 8 ч или отсутствуют).
        t_slot2 = datetime(2026, 11, 26, 16, 30, 0).timestamp()
        sent2 = await fwd.run_tick(bot, sync_channel=False, now_ts=t_slot2)
        assert len(sent2) == 1
        assert sent2[0].chat_id == CHAT_IRKUTSK
        assert sent2[0].post.message_id != by_chat1[CHAT_IRKUTSK]

        # 5. В 18:00 того же дня — у Иркутска дневной лимит 2/2 исчерпан (3-я иркутская новость НЕ уходит!)
        t_18_00 = datetime(2026, 11, 26, 18, 0, 0).timestamp()
        assert await fwd.run_tick(bot, sync_channel=False, now_ts=t_18_00) == []

        # 5. В 18:30 выходит ТОПЛИВНЫЙ дайджест:
        #    - Иркутск уже 2/2 сегодня -> НЕ получает сегодня
        #    - Ангарск 1/2 сегодня и прошло >3.5ч -> ПОЛУЧАЕТ (станет 2/2)
        #    - Шелехов 0/2 сегодня и слот открыт -> ПОЛУЧАЕТ (станет 1/2)
        t_18_30 = datetime(2026, 11, 26, 18, 30, 0).timestamp()
        posts_by_mid["m-fuel"] = _channel_msg(
            "m-fuel",
            "На этот раз подорожали АИ-92, АИ-95 и дизельное топливо на заправках Иркутской области.\n"
            "Роснефть АИ-92: 68,10 руб., КрайсНефть АИ-95: 73,40 руб., БРК: 69,70 руб.\n"
            "#Топливо #ЦеныНаБензин #АЗС38",
            t_18_30 - 300,
        )
        await fwd.sync_and_evaluate(bot, force=True, now_ts=t_18_30)
        sent_fuel = await fwd.run_tick(bot, sync_channel=False, now_ts=t_18_30)
        fuel_chats = {item.chat_id for item in sent_fuel}
        assert fuel_chats == {CHAT_ANGARSK, CHAT_SHELEKHOV}
        assert all(item.post.message_id == "m-fuel" for item in sent_fuel)

        # 6. Утром следующего дня в 09:30 лимит сбросился: старый m-fuel (15ч) старше 12ч и НЕ уходит,
        #    а свежая новость m-fuel-fresh (1ч) успешно уходит в Иркутск
        t_next_morning = datetime(2026, 11, 27, 9, 30, 0).timestamp()
        assert await fwd.run_tick(bot, sync_channel=False, now_ts=t_next_morning) == []
        posts_by_mid["m-irk-next"] = _channel_msg(
            "m-irk-next",
            "🚧 В Иркутске перекрыли движение на ул. Ленина из-за ремонта дороги.",
            t_next_morning - 3600,
        )
        await fwd.sync_and_evaluate(bot, force=True, now_ts=t_next_morning)
        sent_next = await fwd.run_tick(bot, sync_channel=False, now_ts=t_next_morning)
        assert len(sent_next) == 1
        assert sent_next[0].chat_id == CHAT_IRKUTSK
        assert sent_next[0].post.message_id == "m-irk-next"
    finally:
        await fwd.close()
        storage.close()


@pytest.mark.asyncio
async def test_editorial_news_commands_callbacks_and_channel_separation(tmp_path: Path):
    cfg = AppConfig(
        token="t",
        editorial_chat_id=EDITORIAL_ID,
        news_enabled=True,
        news_source_channel_id=SOURCE_CHANNEL_ID,
        news_target_chat_ids=(CHAT_ANGARSK, CHAT_SHELEKHOV, CHAT_IRKUTSK),
        default_enable_ocr=False,
        default_enable_unshorten=False,
        default_enable_dnsbl=False,
        database_path=tmp_path / "ed_news.db",
    )
    storage = ModerationStorage(cfg.database_path, cfg)
    storage.upsert_known_chat(SOURCE_CHANNEL_ID, "Автомобилисты | Иркутская область")
    storage.upsert_known_chat(CHAT_IRKUTSK, "Автомобилисты | Иркутск")
    storage.upsert_known_chat(CHAT_ANGARSK, "Автомобилисты | Ангарск")
    storage.upsert_known_chat(CHAT_SHELEKHOV, "Автомобилисты | Шелехов")

    controller = ModerationController(cfg, storage, FloodDetector())
    assert all(c.chat_id != SOURCE_CHANNEL_ID for c in storage.list_known_chats())

    ch_post = _channel_msg(
        "m-live-1",
        "На заправках Иркутской области подорожали АИ-92 и АИ-95 на КрайсНефти и Роснефти!\n#Топливо #АЗС38",
        datetime.now().timestamp() - 600,
    )
    bot = SimpleNamespace(
        me=SimpleNamespace(user_id=1),
        get_messages=AsyncMock(return_value=SimpleNamespace(messages=[ch_post])),
        send_message=AsyncMock(return_value=SimpleNamespace()),
        delete_message=AsyncMock(),
    )

    try:
        # 1. Приход поста из канала оценивается как топливный дайджест для всех 3 городов
        await controller.process_message(bot, ch_post, timestamp_ms=ch_post.timestamp)
        stored = storage.get_channel_news_post("m-live-1")
        assert stored is not None
        assert stored.evaluated is True
        assert stored.digest_type == DIGEST_FUEL
        assert set(stored.target_cities) == {CITY_IRKUTSK, CITY_ANGARSK, CITY_SHELEKHOV}
        bot.delete_message.assert_not_awaited()

        # 2. Команда /news off и /news on из Редакции
        await controller.process_message(bot, _editorial_msg("c1", "/news off"), timestamp_ms=1000)
        assert storage.is_news_enabled() is False
        await controller.process_message(bot, _editorial_msg("c2", "/news on"), timestamp_ms=1001)
        assert storage.is_news_enabled() is True

        # 3. Команда /news открывает карточку со статусом по городам и кнопками
        await controller.process_message(bot, _editorial_msg("c3", "/news"), timestamp_ms=1002)
        last_call = bot.send_message.call_args
        assert "Автопересылка новостей по городам" in last_call.kwargs["text"]
        assert "до 2 новостей/день" in last_call.kwargs["text"]
        kb_payloads = [btn.payload for row in last_call.kwargs["attachments"][0].payload.buttons for btn in row]
        assert "ctrl:news_tog:0" in kb_payloads
        assert "ctrl:news_sync:0" in kb_payloads
        assert "ctrl:news_now:0" in kb_payloads

        # 4. Кнопка в главном пульте /panel содержит переход в раздел новостей
        await controller.process_message(bot, _editorial_msg("c4", "/panel"), timestamp_ms=1003)
        panel_payloads = [
            btn.payload
            for row in bot.send_message.call_args.kwargs["attachments"][0].payload.buttons
            for btn in row
        ]
        assert "ctrl:news:0" in panel_payloads

        # 5. Нажатие callback ctrl:news_tog:0 переключает состояние
        cb = SimpleNamespace(
            bot=bot,
            message=_editorial_msg("ed-m", "panel"),
            callback=SimpleNamespace(
                callback_id="cb-n",
                payload="ctrl:news_tog:0",
                user=SimpleNamespace(user_id=300, first_name="Евгений"),
            ),
            answer=AsyncMock(),
            ack=AsyncMock(),
        )
        await controller.handle_callback(cb)
        assert storage.is_news_enabled() is False
        cb.answer.assert_awaited_once()

        # 6. Добавление бота в канал (BotAdded с ChatType.CHANNEL) не записывает канал в known_chats
        dp = MagicMock()
        captured_bot_added = {}

        def _fake_bot_added():
            def _dec(fn):
                captured_bot_added["fn"] = fn
                return fn
            return _dec

        dp.bot_added.side_effect = _fake_bot_added
        register_handlers(dp, controller)
        await captured_bot_added["fn"](
            SimpleNamespace(
                bot=bot,
                chat_id=SOURCE_CHANNEL_ID,
                chat=SimpleNamespace(type=ChatType.CHANNEL, title="Автомобилисты | Иркутская область"),
            )
        )
        assert all(c.chat_id != SOURCE_CHANNEL_ID for c in storage.list_known_chats())
    finally:
        await controller.news_forwarder.close()
        storage.close()


def test_breaking_daytime_traffic_news_not_rejected_as_noon_digest():
    breaking = (
        "🚗 Девятибалльные пробки сковали Иркутск в обед\n"
        "📍 Место: центр Иркутска\n"
        "Движение парализовано после нескольких ДТП.\n\n"
        "#Пробки38 #Иркутск"
    )
    assert classify_digest_kind(breaking) == DIGEST_NONE
    ev = evaluate_news_heuristic(strip_channel_footer(breaking), raw_text=breaking)
    assert ev.digest_type == DIGEST_NONE
    assert ev.target_cities == (CITY_IRKUTSK,)
    assert ev.is_eligible(0.65) is True


@pytest.mark.asyncio
async def test_news_freshness_decay_and_fuel_digest_24h_dedup(tmp_path: Path):
    cfg = AppConfig(
        token="t",
        news_enabled=True,
        news_source_channel_id=SOURCE_CHANNEL_ID,
        news_target_chat_ids=(CHAT_IRKUTSK,),
        news_chat_topics={CHAT_IRKUTSK: CITY_IRKUTSK},
        news_daily_limit=2,
        news_min_post_age_minutes=1,
        news_min_interest_score=0.65,
        database_path=tmp_path / "fresh_fuel.db",
    )
    storage = ModerationStorage(cfg.database_path, cfg)
    fwd = NewsForwarder(cfg, storage, rng=random.Random(1))
    now_ts = datetime(2026, 11, 26, 10, 0, 0).timestamp()

    try:
        # 1. Свежий пост (0.78, 10 мин) должен победить старый (0.82, 5 часов: 0.82 - 0.125 = 0.695)
        storage.upsert_channel_news_post(
            message_id="old-high",
            channel_id=SOURCE_CHANNEL_ID,
            published_at=now_ts - 5 * 3600,
            raw_text="Старая новость Иркутск",
            clean_text="Старая новость Иркутск",
            simhash="1111111111111111",
            has_media=False,
        )
        storage.save_channel_news_evaluation(
            "old-high",
            is_irkutsk_related=True,
            is_ad=False,
            interest_score=0.82,
            eval_source="llm",
            eval_reason="ok",
            eligible=True,
            target_cities=(CITY_IRKUTSK,),
            digest_type=DIGEST_NONE,
        )
        storage.upsert_channel_news_post(
            message_id="fresh-good",
            channel_id=SOURCE_CHANNEL_ID,
            published_at=now_ts - 600,
            raw_text="Свежая новость Иркутск",
            clean_text="Свежая новость Иркутск",
            simhash="2222222222222222",
            has_media=False,
        )
        storage.save_channel_news_evaluation(
            "fresh-good",
            is_irkutsk_related=True,
            is_ad=False,
            interest_score=0.78,
            eval_source="llm",
            eval_reason="ok",
            eligible=True,
            target_cities=(CITY_IRKUTSK,),
            digest_type=DIGEST_NONE,
        )
        bot = SimpleNamespace(
            get_messages=AsyncMock(
                return_value=SimpleNamespace(
                    messages=[
                        SimpleNamespace(body=SimpleNamespace(mid="fresh-good")),
                        SimpleNamespace(body=SimpleNamespace(mid="old-high")),
                    ]
                )
            ),
            send_message=AsyncMock(return_value=SimpleNamespace()),
        )
        sent = await fwd.run_tick(bot, sync_channel=False, now_ts=now_ts)
        assert len(sent) == 1
        assert sent[0].post.message_id == "fresh-good"

        # 2. Дедупликация топливного дайджеста: 2-й топливный пост за 24 ч не отправляется
        storage.upsert_channel_news_post(
            message_id="fuel-1",
            channel_id=SOURCE_CHANNEL_ID,
            published_at=now_ts - 3600,
            raw_text="Топливо 1",
            clean_text="Топливо 1",
            simhash="3333333333333333",
            has_media=False,
        )
        storage.save_channel_news_evaluation(
            "fuel-1",
            is_irkutsk_related=True,
            is_ad=False,
            interest_score=0.90,
            eval_source="llm",
            eval_reason="ok",
            eligible=True,
            target_cities=(CITY_IRKUTSK,),
            digest_type=DIGEST_FUEL,
        )
        storage.record_news_delivery("fuel-1", SOURCE_CHANNEL_ID, CHAT_IRKUTSK, now_ts - 16 * 3600)

        storage.upsert_channel_news_post(
            message_id="fuel-2",
            channel_id=SOURCE_CHANNEL_ID,
            published_at=now_ts - 300,
            raw_text="Топливо 2",
            clean_text="Топливо 2",
            simhash="4444444444444444",
            has_media=False,
        )
        storage.save_channel_news_evaluation(
            "fuel-2",
            is_irkutsk_related=True,
            is_ad=False,
            interest_score=0.95,
            eval_source="llm",
            eval_reason="ok",
            eligible=True,
            target_cities=(CITY_IRKUTSK,),
            digest_type=DIGEST_FUEL,
        )
        assert storage.has_forwarded_digest_since(
            SOURCE_CHANNEL_ID, CHAT_IRKUTSK, DIGEST_FUEL, now_ts - 24 * 3600
        ) is True
        eve_ts = datetime(2026, 11, 26, 17, 0, 0).timestamp()
        # Добавим свежую обычную новость для вечера (old-high уже старше вечернего порога 8 ч)
        storage.upsert_channel_news_post(
            message_id="eve-regular",
            channel_id=SOURCE_CHANNEL_ID,
            published_at=eve_ts - 2 * 3600,
            raw_text="Вечерняя новость Иркутск",
            clean_text="Вечерняя новость Иркутск",
            simhash="5555555555555555",
            has_media=False,
        )
        storage.save_channel_news_evaluation(
            "eve-regular",
            is_irkutsk_related=True,
            is_ad=False,
            interest_score=0.75,
            eval_source="llm",
            eval_reason="ok",
            eligible=True,
            target_cities=(CITY_IRKUTSK,),
            digest_type=DIGEST_NONE,
        )
        bot.get_messages = AsyncMock(
            return_value=SimpleNamespace(
                messages=[
                    SimpleNamespace(body=SimpleNamespace(mid="eve-regular")),
                    SimpleNamespace(body=SimpleNamespace(mid="fuel-2")),
                ]
            )
        )
        sent_eve = await fwd.run_tick(bot, sync_channel=False, now_ts=eve_ts)
        # Должен уйти eve-regular (обычная новость), а не второй топливный fuel-2
        assert len(sent_eve) == 1
        assert sent_eve[0].post.message_id == "eve-regular"
    finally:
        await fwd.close()
        storage.close()
