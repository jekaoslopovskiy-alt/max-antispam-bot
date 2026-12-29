"""Тесты детектора рекламы, анти-обхода и триггеров LLM."""

from bot.ad_filter import (
    MessageSnapshot,
    check_ad,
    compute_simhash,
    extract_phones,
    has_mixed_script_evasion,
    should_check_with_llm,
    simhash_distance,
    strip_invisible,
    translit_to_cyrillic,
)
from bot.config import ChatPolicy


def _policy(**kwargs) -> ChatPolicy:
    return ChatPolicy(chat_id=100, **kwargs)


def _msg(text: str = "", **kwargs) -> MessageSnapshot:
    return MessageSnapshot(chat_id=100, user_id=42, message_id="mid-1", text=text, **kwargs)


def test_allows_normal_and_private_classified_messages():
    policy = _policy(allow_private_ads=True, block_links=False)
    allowed = [
        "Всем привет! Подскажите, кто где меняет масло в коробке?",
        "Купил вчера зимнюю резину за 24000 руб, держит отлично.",
        "Продам свои б/у шины R16 Michelin, лежат в гараже, 15000 руб, +7 999 123-45-67",
        "Отдам коврики на Весту, самовывоз вечером.",
    ]
    for text in allowed:
        decision = check_ad(_msg(text), policy)
        assert not decision.is_violation, f"Ложное срабатывание на: {text} ({decision.reason})"


def test_blocks_private_classified_when_disallowed():
    policy = _policy(allow_private_ads=False, block_links=False)
    decision = check_ad(
        _msg("Продам шины R16, 15000 руб, пишите в лс +7 999 123-45-67"),
        policy,
    )
    assert decision.is_violation
    assert decision.matched_rule == "ad_heuristic"


def test_blocks_external_links_and_invites():
    policy = _policy(block_links=True)
    for text in (
        "Заходите в наш канал t.me/auto_promo_channel",
        "Смотрите цены на https://spam-shop.ru/catalog",
        "Подробности на auto-promo.com",
    ):
        decision = check_ad(_msg(text), policy)
        assert decision.is_violation
        assert decision.category == "ad"


def test_allows_whitelisted_domain():
    policy = _policy(block_links=True)
    decision = check_ad(
        _msg("Официальная проверка штрафов: https://гибдд.рф или https://gosuslugi.ru/auto"),
        policy,
        whitelist_domains=["гибдд.рф", "gosuslugi.ru"],
    )
    assert not decision.is_violation


def test_blocks_markup_and_share_hidden_urls():
    policy = _policy(block_links=True)
    decision_markup = check_ad(_msg("Нажми сюда", markup_urls=("https://promo-site.ru",)), policy)
    assert decision_markup.is_violation

    decision_share = check_ad(
        _msg("Посмотри", attachment_texts=("Супер скидка t.me/bonus_bot",)),
        policy,
    )
    assert decision_share.is_violation


def test_anti_evasion_unicode_zalgo_circled_mixed_translit_and_spoken_phone():
    # Математические стилизованные и обведённые символы + Zalgo-диакритика
    assert strip_invisible("𝐩𝐫𝐨𝐝𝐚𝐦 ⓒⓐⓢⓘⓝⓞ") == "prodam casino"
    assert strip_invisible("к\u0301а\u0302з\u0303и\u0304н\u0305о") == "казино"
    assert has_mixed_script_evasion("Лучший автoсeрвис")  # латинские 'o', 'e' внутри русского слова
    assert "казино" in translit_to_cyrillic("kazino bonus")

    policy = _policy()
    assert check_ad(_msg("Заходи в k\u200bазин0 и забирай бонус"), policy).is_violation
    assert check_ad(_msg("Играй в ⓒⓐⓢⓘⓝⓞ прямо сейчас"), policy).is_violation
    assert check_ad(_msg("Luchshee kazino 1win"), policy).is_violation

    phones = extract_phones("Звоните восемь девятьсот девяносто девять 123 45 67")
    assert phones == ["79991234567"]


def test_simhash_similarity():
    h1 = compute_simhash("Срочный выкуп авто дорого в Иркутске звоните прямо сейчас")
    h2 = compute_simhash("Срочный выкуп авто дорого в Иркутске звоните сегодня")
    h3 = compute_simhash("Подскажите где поменять тормозные колодки на весте")
    assert simhash_distance(h1, h2) <= 10
    assert simhash_distance(h1, h3) > 10


def test_custom_banword_and_commercial_scoring():
    policy = _policy(block_links=False, ad_strictness="medium", allow_private_ads=True)
    bw_decision = check_ad(_msg("Лучший автоломбард в городе"), policy, custom_banwords=["автоломбард"])
    assert bw_decision.is_violation
    assert bw_decision.matched_rule == "custom_banword"

    ad_decision = check_ad(
        _msg("Автоподбор под ключ по всей РФ! Скидка по промокоду AUTO10, ссылка в профиле"),
        policy,
    )
    assert ad_decision.is_violation
    assert ad_decision.matched_rule == "ad_heuristic"


def test_should_check_with_llm_triggers():
    smart_policy = _policy(llm_mode="smart")
    assert not should_check_with_llm(_msg("Привет, кто на встрече?"), smart_policy)
    assert should_check_with_llm(_msg("", image_urls=("https://cdn.example/img.jpg",)), smart_policy)
    assert should_check_with_llm(_msg("Продам свои диски R17, 20000 руб"), smart_policy)
    assert should_check_with_llm(_msg("Звоните восемь девятьсот девяносто девять 111 22 33"), smart_policy)


def test_marketplace_links_allowed_for_recommendations_and_blocked_for_self_promo():
    policy = _policy(block_links=True, allow_marketplace_links=True)

    # Обычные ссылки на товары Ozon и Wildberries не блокируются правилом disallowed_link
    for text in (
        "Вот такой домкрат брал на озоне, держит отлично https://www.ozon.ru/product/domkrat-12345",
        "Держи ссылку на вб https://www.wildberries.ru/catalog/987654/detail.aspx",
        "На озоне брал: https://ozon.ru/t/AbCdEf",
        "Вот коврики https://wb.ru/catalog/123456/detail.aspx",
    ):
        dec = check_ad(_msg(text), policy)
        assert not dec.is_violation, f"Ложное срабатывание на: {text} ({dec.reason})"
        assert should_check_with_llm(_msg(text), policy)

    # Явная самореклама своего товара/магазина и seller/erid ссылки блокируются сразу
    for spam_text in (
        "Наш магазин на ВБ, заказывайте у нас https://www.wildberries.ru/catalog/111/detail.aspx",
        "Собственное производство чехлов, берите на озоне https://ozon.ru/product/555",
        "Заходите к нам: https://www.ozon.ru/seller/avto-shop-123",
        "Кабинет: https://seller.wildberries.ru/items",
        "Крутой товар https://www.ozon.ru/product/999?erid=2Vtzqw123",
    ):
        dec = check_ad(_msg(spam_text), policy)
        assert dec.is_violation, f"Не поймана самореклама: {spam_text}"
        assert dec.matched_rule == "marketplace_self_promo"

    # При отключении allow_marketplace_links они блокируются как обычные внешние ссылки
    strict_policy = _policy(block_links=True, allow_marketplace_links=False)
    dec_off = check_ad(_msg("https://www.ozon.ru/product/123"), strict_policy)
    assert dec_off.is_violation
    assert dec_off.matched_rule == "disallowed_link"

def test_hard_ad_patterns_require_context_and_glued_urls_split():
    from bot.ad_filter import extract_urls

    policy = _policy(block_links=False)
    for benign in (
        "вулкан эмоций, остановил гаишник и мы посмеялись",
        "Закладки?",
    ):
        dec = check_ad(_msg(benign), policy)
        assert not dec.is_violation, f"Ложное срабатывание hard_ad_pattern на: {benign}"

    for spam in (
        "Играй в казино вулкан онлайн, бонус на депозит",
        "Срочно требуется работа закладчиком в городе",
    ):
        dec = check_ad(_msg(spam), policy)
        assert dec.is_violation
        assert dec.matched_rule == "hard_ad_pattern"

    urls = extract_urls(_msg("https://a.ruhttps://b.ru"))
    assert "https://a.ru" in urls
    assert "https://b.ru" in urls
