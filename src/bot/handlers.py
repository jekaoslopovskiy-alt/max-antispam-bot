"""Обработчики событий MAX: полный конвейер анти-спама, редакция, самообучение и метрики."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

from maxapi import Bot, Dispatcher
from maxapi.enums.chat_type import ChatType
from maxapi.enums.intent import Intent
from maxapi.enums.message_link_type import MessageLinkType
from maxapi.enums.upload_type import UploadType
from maxapi.types import (
    BotAdded,
    BotRemoved,
    BotStarted,
    CallbackButton,
    InputMediaBuffer,
    Message,
    MessageCallback,
    MessageCreated,
    MessageEdited,
    MessageRemoved,
    UserAdded,
)
from maxapi.types.attachments import AttachmentButton, Image, Share
from maxapi.types.message import MarkupLink
from maxapi.utils.inline_keyboard import InlineKeyboardBuilder

from bot.ad_filter import (
    MARKETPLACE_DOMAINS,
    MessageSnapshot,
    ModerationDecision,
    check_ad,
    extract_domain,
    extract_phones,
    extract_urls,
    has_marketplace_url,
    is_domain_whitelisted,
    is_marketplace_domain,
    is_marketplace_seller_url,
    matches_competitor_channel,
    should_check_with_llm,
    strip_invisible,
)
from bot.behavior import BehaviorEngine
from bot.config import AppConfig, ChatPolicy
from bot.flood_filter import FloodDetector
from bot.llm_classifier import DeepSeekAdClassifier, detect_image_mime
from bot.media_analyzer import ImageAnalysis, MediaAnalyzer
from bot.ml_engine import LocalMLEngine
from bot.news_forwarder import NewsForwarder, format_forwarded_items_summary
from bot.paid_ads import PAID_AD_TARIFFS, TARIFF_ORDER, PaidAdManager
from bot.storage import DeletedIncident, FeedbackExample, ModerationStorage
from bot.url_checker import UrlChecker

logger = logging.getLogger(__name__)
action_logger = logging.getLogger("bot.actions")


def _log_snippet(text: str, limit: int = 80) -> str:
    clean = " ".join((text or "").split())
    if len(clean) > limit:
        return clean[:limit] + "…"
    return clean

_ADMIN_CACHE_TTL_SECONDS = 300.0
_MAX_REPORT_TEXT_LEN = 2500
_WARN_COOLDOWN_SECONDS = 300.0
_EDITORIAL_DEDUP_SECONDS = 900.0

HARD_SPAM_RULES: frozenset[str] = frozenset({
    "llm_text_ad",
    "llm_vision_ad",
    "hard_ad_pattern",
    "image_phash_block",
    "local_ml_ad",
    "cross_chat_spam",
    "ad_heuristic",
    "malicious_url",
    "competitor_channel",
})

SOFT_WARN_RULES: frozenset[str] = frozenset({
    "disallowed_link",
    "forward_ad",
    "sandbox_or_raid_link",
    "max_length",
    "caps_flood",
})

_MIME_TO_EXT = {
    "image/png": "png",
    "image/gif": "gif",
    "image/webp": "webp",
    "image/jpeg": "jpg",
}


def _read_media_file_sync(path_str: str) -> tuple[str, bytes] | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    return p.name, p.read_bytes()


def _write_media_file_sync(out_path: Path, raw: bytes) -> None:
    out_path.write_bytes(raw)


class AdminCache:
    """Кэш списка администраторов чата с TTL."""

    def __init__(self, ttl_seconds: float = _ADMIN_CACHE_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._cache: dict[int, tuple[float, set[int]]] = {}

    async def is_admin(self, bot: Bot, chat_id: int, user_id: int) -> bool:
        now = time.monotonic()
        entry = self._cache.get(chat_id)
        if entry is not None and (now - entry[0]) < self._ttl:
            return user_id in entry[1]

        admin_ids: set[int] = set()
        marker: int | None = None
        try:
            for _ in range(10):
                res = await bot.get_list_admin_chat(chat_id=chat_id, marker=marker)
                for member in res.members or []:
                    admin_ids.add(member.user_id)
                marker = res.marker
                if marker is None:
                    break
            self._cache[chat_id] = (now, admin_ids)
        except Exception as exc:
            logger.warning("Не удалось получить список админов чата %s: %s", chat_id, exc)
            if entry is not None:
                return user_id in entry[1]
            return False

        return user_id in admin_ids

    def invalidate(self, chat_id: int) -> None:
        self._cache.pop(chat_id, None)


def _collect_body_content(
    body: Any,
    *,
    markup_urls: list[str],
    attachment_texts: list[str],
    attachment_types: list[str],
    image_urls: list[str],
) -> None:
    """Извлекает ссылки разметки, тексты вложений и URL фото из MessageBody (основного или пересланного)."""
    if body is None:
        return

    for elem in getattr(body, "markup", None) or []:
        if isinstance(elem, MarkupLink) and elem.url:
            markup_urls.append(elem.url)
        elif getattr(elem, "type", None) == "link" and getattr(elem, "url", None):
            markup_urls.append(str(elem.url))

    for att in getattr(body, "attachments", None) or []:
        att_type = str(getattr(att, "type", "unknown"))
        attachment_types.append(att_type)
        payload = getattr(att, "payload", None)

        if isinstance(att, Image) or att_type == "image":
            img_url = getattr(payload, "url", None) if payload else None
            if img_url:
                image_urls.append(str(img_url))
        elif isinstance(att, Share) or att_type == "share":
            for part in (getattr(att, "title", None), getattr(att, "description", None)):
                if part:
                    attachment_texts.append(str(part))
            if payload and getattr(payload, "url", None):
                markup_urls.append(str(payload.url))
        elif isinstance(att, AttachmentButton) or att_type == "inline_keyboard":
            buttons = getattr(payload, "buttons", None) if payload else None
            if buttons:
                for row in buttons:
                    for btn in row:
                        btn_url = getattr(btn, "url", None)
                        if btn_url:
                            markup_urls.append(str(btn_url))
                        for btn_part in (getattr(btn, "chat_title", None), getattr(btn, "chat_description", None)):
                            if btn_part:
                                attachment_texts.append(str(btn_part))
        elif att_type == "contact" and payload is not None:
            vcf = getattr(payload, "vcf_info", None)
            if vcf:
                attachment_texts.append(str(vcf))


def build_snapshot(message: Message, timestamp_ms: int) -> MessageSnapshot | None:
    """Преобразует объект Message из maxapi в MessageSnapshot (включая фото и пересланный контент)."""
    chat_id = message.recipient.chat_id
    sender = message.sender
    if chat_id is None or sender is None or not message.body:
        return None

    markup_urls: list[str] = []
    attachment_texts: list[str] = []
    attachment_types: list[str] = []
    image_urls: list[str] = []

    _collect_body_content(
        message.body,
        markup_urls=markup_urls,
        attachment_texts=attachment_texts,
        attachment_types=attachment_types,
        image_urls=image_urls,
    )

    text_parts: list[str] = []
    body_text = (message.body.text or "").strip()
    if body_text:
        text_parts.append(body_text)

    is_forward = False
    forward_from_bot_or_channel = False
    reply_to_text = ""
    reply_to_other_user = False
    if message.link is not None:
        if message.link.type == MessageLinkType.FORWARD:
            is_forward = True
            # В MAX API у постов из каналов link.sender == None
            if message.link.sender is None or getattr(message.link.sender, "is_bot", False):
                forward_from_bot_or_channel = True
            if message.link.chat_id is not None and message.link.chat_id != chat_id:
                forward_from_bot_or_channel = True

            linked_msg = getattr(message.link, "message", None)
            if linked_msg is not None:
                linked_text = (getattr(linked_msg, "text", None) or "").strip()
                if linked_text and linked_text != body_text:
                    text_parts.append(linked_text)
                _collect_body_content(
                    linked_msg,
                    markup_urls=markup_urls,
                    attachment_texts=attachment_texts,
                    attachment_types=attachment_types,
                    image_urls=image_urls,
                )
        elif message.link.type == MessageLinkType.REPLY:
            linked_msg = getattr(message.link, "message", None)
            if linked_msg is not None and getattr(linked_msg, "text", None):
                reply_to_text = str(linked_msg.text)
            linked_sender = getattr(message.link, "sender", None)
            if linked_sender is not None and linked_sender.user_id != sender.user_id:
                reply_to_other_user = True

    dedup_markup_urls = tuple(dict.fromkeys(u for u in markup_urls if u))
    dedup_image_urls = tuple(dict.fromkeys(u for u in image_urls if u))
    combined_body_text = "\n".join(text_parts)

    ts = (timestamp_ms / 1000.0) if timestamp_ms > 0 else time.time()
    return MessageSnapshot(
        chat_id=chat_id,
        user_id=sender.user_id,
        message_id=message.body.mid,
        text=combined_body_text,
        markup_urls=dedup_markup_urls,
        attachment_texts=tuple(attachment_texts),
        attachment_types=tuple(attachment_types),
        image_urls=dedup_image_urls,
        is_forward=is_forward,
        forward_from_bot_or_channel=forward_from_bot_or_channel,
        reply_to_text=reply_to_text,
        reply_to_other_user=reply_to_other_user,
        timestamp=ts,
    )


_RULE_LABELS: dict[str, str] = {
    "llm_text_ad": "реклама в тексте (ИИ)",
    "llm_vision_ad": "реклама на фото (ИИ)",
    "disallowed_link": "внешняя ссылка",
    "forward_ad": "рекламный репост",
    "ad_heuristic": "признаки рекламы",
    "hard_ad_pattern": "запрещённая реклама",
    "competitor_channel": "сторонний канал (ДТП 38)",
    "image_phash_block": "повтор рекламного баннера",
    "local_ml_ad": "авто-фильтр рекламы",
    "cross_chat_spam": "рассылка по разным чатам",
    "malicious_url": "опасная ссылка",
    "cas_banlist": "автор в чёрном списке",
    "sandbox_or_raid_link": "ссылка от новичка",
    "raid_forward": "пересылка во время рейда",
    "marketplace_self_promo": "самореклама на маркетплейсе",
    "caps_flood": "много заглавных букв",
    "max_length": "слишком длинный текст",
    "excessive_newlines": "флуд переносами",
    "repeated_chars": "повторяющиеся символы",
    "rate_limit": "слишком частые сообщения",
    "duplicate_text": "повтор сообщения",
    "fuzzy_duplicate": "похожие повторы",
    "media_burst": "флуд стикерами/фото",
    "custom_banword": "стоп-слово",
}


def _human_rule_label(rule: str) -> str:
    return _RULE_LABELS.get(rule, rule)


def build_deletion_warning_text(decision: ModerationDecision, ad_contact: str = "") -> str:
    """Формирует уведомление в чат после удаления сообщения (для рекламы — с тарифами)."""
    if decision.category == "ad" and decision.matched_rule != "competitor_channel":
        contact = (ad_contact or "").strip()
        contact_line = (
            f"По заказу рекламы и оплате пишите напрямую: {contact}."
            if contact
            else "По заказу рекламы и оплате пишите администратору чата."
        )
        return (
            f"Сообщение удалено автоматически ({decision.reason}).\n"
            "Официальное размещение рекламы в чате: "
            "пост — 600 ₽ · закреп 24 ч — 1 000 ₽ · закреп 48 ч — 1 500 ₽ · "
            "пакет 12 постов — 4 000 ₽ (+ 2 закрепа — 5 000 ₽).\n"
            f"{contact_line}\n"
            "Если это ошибка, редакция проверит и восстановит сообщение."
        )
    return (
        f"Сообщение удалено автоматически ({decision.reason}). "
        "Если это ошибка, редакция проверит и восстановит его."
    )


def build_editorial_keyboard(
    incident_id: int,
    *,
    chat_id: int | None = None,
    domain_to_whitelist: str | None = None,
    is_exempt: bool = False,
    is_cas_banned: bool = False,
) -> Any:
    """Создаёт понятные инлайн-кнопки разбора инцидента и быстрого управления ботом в Редакции."""
    kb = InlineKeyboardBuilder()
    kb.row(
        CallbackButton(
            text="✅ Спам",
            payload=f"mod:right:{incident_id}",
            intent=Intent.POSITIVE,
        ),
        CallbackButton(
            text="↩️ Вернуть",
            payload=f"mod:restore:{incident_id}",
            intent=Intent.DEFAULT,
        ),
    )
    if is_cas_banned:
        kick_btn = CallbackButton(
            text="🔓 Разбан",
            payload=f"mod:uncas:{incident_id}",
            intent=Intent.DEFAULT,
        )
    else:
        kick_btn = CallbackButton(
            text="🚫 В бан",
            payload=f"mod:kick:{incident_id}",
            intent=Intent.NEGATIVE,
        )
    kb.row(
        kick_btn,
        CallbackButton(
            text="❌ Ошибка",
            payload=f"mod:wrong:{incident_id}",
            intent=Intent.DEFAULT,
        ),
    )

    kb.row(
        CallbackButton(
            text="🛡 Снова проверять автора" if is_exempt else "🤝 Не проверять автора",
            payload=f"mod:{'unexempt' if is_exempt else 'exempt'}:{incident_id}",
            intent=Intent.DEFAULT,
        )
    )
    if domain_to_whitelist:
        short_dom = domain_to_whitelist[:20]
        kb.row(
            CallbackButton(
                text=f"🌐 Разрешить {short_dom}",
                payload=f"mod:wl:{incident_id}",
                intent=Intent.DEFAULT,
            )
        )

    nav_row: list[CallbackButton] = []
    if chat_id is not None:
        nav_row.append(
            CallbackButton(
                text="⚙️ Этот чат",
                payload=f"ctrl:open:{chat_id}",
                intent=Intent.DEFAULT,
            )
        )
    nav_row.append(
        CallbackButton(
            text="🎛 Пульт",
            payload="ctrl:open:0",
            intent=Intent.DEFAULT,
        )
    )
    kb.row(*nav_row)
    return kb.as_markup()


def _extract_incident_whitelist_candidate(
    incident: DeletedIncident,
    whitelist_domains: list[str],
    *,
    allow_marketplace_links: bool = True,
) -> str | None:
    """Возвращает первый домен из инцидента, который ещё не в белом списке."""
    extra_texts = tuple(p for p in (incident.attachment_texts, incident.ocr_text) if p)
    snap = MessageSnapshot(
        chat_id=incident.chat_id,
        user_id=incident.user_id,
        message_id=incident.original_message_id,
        text=incident.text,
        markup_urls=incident.markup_urls,
    )
    for url in extract_urls(snap, extra_texts=extra_texts):
        dom = extract_domain(url)
        if allow_marketplace_links and is_marketplace_domain(dom):
            continue
        if dom and not is_domain_whitelisted(dom, whitelist_domains):
            return dom
    return None


def format_incident_card(incident: DeletedIncident, extra_status: str | None = None) -> str:
    """Форматирует понятную карточку удалённого сообщения для чата редакции."""
    username_part = f" (@{incident.username})" if incident.username else ""
    body_text = incident.text.strip()
    if len(body_text) > _MAX_REPORT_TEXT_LEN:
        body_text = body_text[:_MAX_REPORT_TEXT_LEN] + "…"
    if not body_text:
        body_text = "(без текста — только фото или вложение)"

    lines = [
        f"🗑️ Удалено сообщение #{incident.id} · {incident.chat_title}",
        f"👤 Автор: {incident.user_name}{username_part}",
        f"⚖️ Причина: {_human_rule_label(incident.matched_rule)} — {incident.reason}",
        "",
        "📝 Текст сообщения:",
        body_text,
    ]
    if incident.attachment_texts:
        lines.append(f"\n📎 Во вложении: {incident.attachment_texts[:500]}")
    if incident.ocr_text:
        lines.append(f"🔎 Текст на фото: {incident.ocr_text[:400]}")
    if incident.markup_urls:
        lines.append("🔗 Ссылки: " + ", ".join(incident.markup_urls[:5]))
    if incident.media_paths:
        lines.append(f"🖼️ Фото: {len(incident.media_paths)} шт.")
    if extra_status:
        lines.append(f"\n{extra_status}")
    return "\n".join(lines)


def format_quality_report(report: dict[str, Any]) -> str:
    """Форматирует отчёт метрик качества, точности и стоимости LLM."""
    days = report["days"]
    prec = f"{report['precision'] * 100:.1f}%" if report["precision"] is not None else "н/д"
    fpr = f"{report['fpr'] * 100:.1f}%" if report["fpr"] is not None else "н/д"
    cache_pct = f"{report['llm_cache_rate'] * 100:.1f}%"

    lines = [
        f"📊 Отчёт и статистика за {days} дн.:",
        f"• Удалено сообщений: {report['deletions_total']} (реклама: {report['deletions_ad']}, флуд: {report['deletions_flood']}, киков: {report['kicks']})",
        f"• Проверено редакцией: {report['fb_total']} (спам: {report['fb_block']}, ошибки: {report['fb_allow']})",
        f"• Точность: {prec} · Ошибочных удалений: {fpr}",
        f"• Проверки ИИ: {report['llm_total']} (из кэша: {report['llm_cache_hits']} / {cache_pct}, ср. ответ: {report['llm_avg_latency_ms']} мс, фото: {report['vision_calls']})",
        f"• Токены ИИ: запрос {report['prompt_tokens']}, ответ {report['completion_tokens']}",
        f"• Чёрный список: {report['cas_count']} чел. · База рекламных фото: {report['phash_count']} шт.",
    ]
    if report["top_rules"]:
        top_str = ", ".join(f"{_human_rule_label(r)}: {c}" for r, c in report["top_rules"])
        lines.append(f"• Чаще всего срабатывало: {top_str}")
    if report["fp_by_rule"]:
        fp_str = ", ".join(f"{_human_rule_label(r)}: {c}" for r, c in report["fp_by_rule"])
        lines.append(f"• Чаще всего ошибалось: {fp_str}")
    eng = report.get("news_engagement") or {}
    if eng.get("total_deliveries", 0) > 0:
        lines.append("")
        lines.append(
            f"📰 Отклик на новости (60 мин после поста): {eng['total_deliveries']} пост., "
            f"без ответов: {eng.get('silent_count', 0)}"
        )
        for item in eng.get("top_posts", [])[:5]:
            snip = item.get("text_snippet") or "(без текста)"
            lines.append(
                f"• «{snip}» — {item['replies']} отв. ({item['unique_users']} чел.)"
            )
    return "\n".join(lines)


def _format_help() -> str:
    return (
        "🛡️ Пульт управления модератором MAX (только чат Редакция)\n\n"
        "Взаимодействие с ботом в ЛС и других группах отключено.\n"
        "Каждое удалённое сообщение присылается сюда с кнопками разбора и управления.\n\n"
        "Интерактивный пульт с кнопками: /panel\n\n"
        "Команды настройки (по умолчанию для всех чатов, или укажите chat_id первым аргументом):\n"
        "/panel — открыть кнопочный пульт управления ботом\n"
        "/news [on|off|sync|now] — автопересылка иркутских новостей из канала в чаты\n"
        "/chats — список модерируемых чатов\n"
        "/status [chat_id] — настройки и статистика\n"
        "/metrics [дней] — точность (Precision/FPR), кэш и токены LLM\n"
        "/mod [chat_id] on|off — включить/выключить модерацию\n"
        "/llm [chat_id] smart|all|off — режим DeepSeek (текст + фото)\n"
        "/ml [chat_id] on|off — локальный быстрый ML-фильтр (TF-IDF)\n"
        "/ocr [chat_id] on|off — локальный OCR + QR на фото\n"
        "/private [chat_id] on|off — разрешить/запретить частные объявления\n"
        "/links [chat_id] on|off — блокировка внешних ссылок\n"
        "/marketplaces [chat_id] on|off — ссылки на Ozon/WB (с проверкой на саморекламу)\n"
        "/forwards [chat_id] on|off — проверка рекламных репостов\n"
        "/strictness [chat_id] low|medium|high — чувствительность правил\n"
        "/flood [chat_id] <сообщ> <сек> — лимит флуда\n"
        "/sandbox [chat_id] <часов> <сообщ> — карантин новичков (0 0 = выкл)\n"
        "/crosschat [chat_id] <чатов> <сек> — кросс-чат детектор спама (0 0 = выкл)\n"
        "/raid [chat_id] on|off — ручной режим анти-рейда\n"
        "/cas add|del|list <user_id> [причина] — межчатовый чёрный список\n"
        "/kick_after [chat_id] <N> — авто-кик после N нарушений (0 = только удаление)\n"
        "/banword add|del|list <фраза> — стоп-слова\n"
        "/whitelist add|del|list <домен> — разрешённые домены\n"
        "/allow_ad <user_id> [дней] [заметка] — разрешить рекламу от пользователя\n"
        "/allow_post [дней] <фраза> | list | del <id> — разрешить рекламный пост/тему\n"
        "/exempt <user_id> [дней] [заметка] | list / /unexempt <user_id> — исключения\n"
        "💡 Также можно переслать рекламный пост прямо сюда в Редакцию — бот предложит кнопки разрешения.\n"
        "/learn_stats — статистика обучения от редакции\n"
        "/logs [chat_id] — последние 10 инцидентов"
    )


def _llm_mode_label(mode: str) -> str:
    return {"smart": "умный (спорные)", "all": "все сообщения", "off": "выключен"}.get(mode, mode)


def _strictness_label(level: str) -> str:
    return {"low": "низкая", "medium": "средняя", "high": "высокая"}.get(level, level)


def _format_status(
    policy: ChatPolicy,
    title: str,
    stats: dict[str, int],
    banwords_cnt: int,
    wl_cnt: int,
    llm_configured: bool,
    fb_stats: dict[str, int],
    cas_cnt: int,
    raid_active: bool,
) -> str:
    state = "включена" if policy.enabled else "выключена"
    links = "блокируются" if policy.block_links else "разрешены"
    mkt = "разрешены (с проверкой)" if policy.allow_marketplace_links else "как обычные ссылки"
    fwds = "проверяются" if policy.block_forwards_with_ads else "игнорируются"
    priv = "разрешены" if policy.allow_private_ads else "запрещены"
    llm_txt = f"{policy.llm_mode} (порог {policy.llm_confidence:.2f})" if llm_configured else "выкл"
    kick_txt = "только удаление" if policy.strikes_to_kick <= 0 else f"после {policy.strikes_to_kick} нарушений"
    return (
        f"📊 Настройки ({title}, id={policy.chat_id}):\n"
        f"• Модерация: {state} | Анти-рейд: {'АКТИВЕН' if raid_active else 'норма'}\n"
        f"• DeepSeek ML/Vision: {llm_txt} | Локальный ML: {'вкл' if policy.enable_local_ml else 'выкл'}\n"
        f"• OCR/QR на фото: {'вкл' if policy.enable_ocr else 'выкл'} | pHash порог: ≤{policy.phash_distance}\n"
        f"• Раскрытие ссылок/DNSBL: {'вкл' if policy.enable_unshorten else 'выкл'} / {'вкл' if policy.enable_dnsbl else 'выкл'}\n"
        f"• Частные объявления: {priv} | Ссылки: {links} | Ozon/WB: {mkt} | Репосты: {fwds}\n"
        f"• Песочница: {policy.sandbox_hours} ч. / {policy.sandbox_messages} сообщ. | Кросс-чат: {policy.cross_chat_threshold} чата / {policy.cross_chat_window_seconds} с\n"
        f"• Антифлуд: {policy.flood_max_messages} / {policy.flood_window_seconds} с (fuzzy ≥ {policy.fuzzy_dup_ratio}%)\n"
        f"• Авто-кик: {kick_txt} | Local CAS: {cas_cnt} чел.\n"
        f"• Стоп-слов: {banwords_cnt} | Белый список доменов: {wl_cnt}\n"
        f"• Разметка редакции: {fb_stats['total']} (верно: {fb_stats['block']}, ошибка: {fb_stats['allow']})\n\n"
        f"📈 Удалений: {stats['total']} (реклама: {stats['ad']}, флуд: {stats['flood']}, киков: {stats['kicked']})"
    )


def _extract_optional_chat_id(args: list[str]) -> tuple[int | None, list[str]]:
    if args and args[0].lstrip("-").isdigit() and len(args[0]) >= 6:
        return int(args[0]), args[1:]
    return None, args


def _extract_negative_chat_id(args: list[str]) -> tuple[int | None, list[str]]:
    if args and args[0].startswith("-") and args[0][1:].isdigit() and len(args[0]) >= 6:
        return int(args[0]), args[1:]
    return None, args


class ModerationController:
    """Связывает 5 уровней анти-спама, чат редакции, самообучение и MAX Bot API."""

    def __init__(
        self,
        config: AppConfig,
        storage: ModerationStorage,
        flood_detector: FloodDetector,
        llm_classifier: DeepSeekAdClassifier | None = None,
        *,
        behavior: BehaviorEngine | None = None,
        media_analyzer: MediaAnalyzer | None = None,
        url_checker: UrlChecker | None = None,
        ml_engine: LocalMLEngine | None = None,
        news_forwarder: NewsForwarder | None = None,
        paid_ad_manager: PaidAdManager | None = None,
    ) -> None:
        self.config = config
        self.storage = storage
        self.flood_detector = flood_detector
        self.llm_classifier = llm_classifier or DeepSeekAdClassifier(config, storage=storage)
        self.behavior = behavior or BehaviorEngine(storage)
        self.media_analyzer = media_analyzer or MediaAnalyzer()
        self.url_checker = url_checker or UrlChecker(config.safe_browsing_api_key)
        self.ml_engine = ml_engine or LocalMLEngine()
        self.news_forwarder = news_forwarder or NewsForwarder(config, storage)
        self.paid_ad_manager = paid_ad_manager or PaidAdManager(config, storage)
        if config.news_source_channel_id is not None:
            self.storage.remove_known_chat(config.news_source_channel_id)
        self.admin_cache = AdminCache()
        self._chat_titles: dict[int, str] = {}
        self._feedback_cache: list[FeedbackExample] = []
        self._feedback_version: int = 0
        self._recent_messages: dict[int, deque[tuple[float, int, str]]] = defaultdict(
            lambda: deque(maxlen=10)
        )
        self._pending_forward_perms: dict[str, tuple[int | None, str, str]] = {}
        self._awaiting_ad_editor: dict[int, float] = {}
        self._ad_drafts: dict[str, dict[str, Any]] = {}
        self._warn_cooldown: dict[tuple[int, int], float] = {}
        self._dm_pitch_cooldown: dict[tuple[int, int], float] = {}
        self._recent_editorial_cards: dict[tuple[int, int, str, str], float] = {}
        self.refresh_feedback_cache()
        self.config.media_backup_dir.mkdir(parents=True, exist_ok=True)

    def refresh_feedback_cache(self) -> None:
        """Обновляет кэш примеров редакции и дообучает локальный ML без чтения БД на каждом сообщении."""
        all_fb = self.storage.get_all_feedback_examples(limit=500)
        self._feedback_cache = all_fb
        self._feedback_version = self.storage.get_feedback_version()
        self.ml_engine.fit(all_fb)

    def run_auto_learn(self, *, min_age_hours: float = 48.0, limit: int = 100) -> int:
        """Автоматически подтверждает старые pending-инциденты по надёжным правилам и дообучает ML."""
        count = self.storage.auto_confirm_pending_incidents(
            min_age_hours=min_age_hours,
            limit=limit,
        )
        if count > 0:
            self.refresh_feedback_cache()
            action_logger.info("AUTO_LEARN_CONFIRMED count=%s", count)
        return count

    @staticmethod
    def _format_expiry_label(expires_at: float | None) -> str:
        if expires_at is None:
            return "бессрочно"
        rem_sec = max(0.0, expires_at - time.time())
        rem_hours = max(1, int(rem_sec // 3600))
        if rem_hours >= 24:
            return f"ещё {rem_hours // 24} дн."
        return f"ещё {rem_hours} ч."

    def _get_recent_context(self, chat_id: int, current_user_id: int, now_ts: float) -> tuple[str, ...]:
        buf = self._recent_messages.get(chat_id)
        if not buf:
            return ()
        cutoff = now_ts - 600.0
        items = [txt for ts, uid, txt in buf if ts >= cutoff and uid != current_user_id and txt]
        return tuple(items[-3:])

    async def _handle_editorial_forward(self, bot: Bot, message: Message) -> None:
        """Если в Редакцию переслали пост — предлагает в 1 клик разрешить автора или текст как рекламу."""
        chat_id = message.recipient.chat_id
        if chat_id is None or message.link is None or message.link.type != MessageLinkType.FORWARD:
            return

        linked_msg = getattr(message.link, "message", None)
        fwd_text = (
            getattr(linked_msg, "text", None)
            or (message.body.text if message.body else None)
            or ""
        ).strip()
        fwd_sender = getattr(message.link, "sender", None)
        fwd_uid: int | None = None
        fwd_name = "Автор"
        if fwd_sender is not None and not getattr(fwd_sender, "is_bot", False):
            fwd_uid = fwd_sender.user_id
            fwd_name = getattr(fwd_sender, "first_name", None) or "Автор"

        if not fwd_text and fwd_uid is None:
            return

        token = uuid.uuid4().hex[:10]
        if len(self._pending_forward_perms) >= 200:
            oldest_key = next(iter(self._pending_forward_perms))
            self._pending_forward_perms.pop(oldest_key, None)
        self._pending_forward_perms[token] = (fwd_uid, fwd_name, fwd_text)

        kb = InlineKeyboardBuilder()
        if fwd_uid is not None:
            kb.row(
                CallbackButton(
                    text="✅ Разрешить автора на 7 дней",
                    payload=f"adperm:user:{fwd_uid}:7",
                    intent=Intent.POSITIVE,
                )
            )
            kb.row(
                CallbackButton(
                    text="✅ Разрешить автора на 30 дней",
                    payload=f"adperm:user:{fwd_uid}:30",
                    intent=Intent.POSITIVE,
                )
            )
            kb.row(
                CallbackButton(
                    text="♾️ Разрешить автора навсегда",
                    payload=f"adperm:user:{fwd_uid}:0",
                    intent=Intent.DEFAULT,
                )
            )
        if fwd_text:
            kb.row(
                CallbackButton(
                    text="📝 Разрешить пост на 7 дней",
                    payload=f"adperm:post:{token}:7",
                    intent=Intent.DEFAULT,
                )
            )
            kb.row(
                CallbackButton(
                    text="📝 Разрешить пост на 30 дней",
                    payload=f"adperm:post:{token}:30",
                    intent=Intent.DEFAULT,
                )
            )
            kb.row(
                CallbackButton(
                    text="♾️ Разрешить пост навсегда",
                    payload=f"adperm:post:{token}:0",
                    intent=Intent.DEFAULT,
                )
            )

        author_line = f"👤 Автор: {fwd_name} (id={fwd_uid})" if fwd_uid is not None else "👤 Автор: скрыт настройками приватности"
        preview = (fwd_text[:400] + "…") if len(fwd_text) > 400 else (fwd_text or "(без текста)")
        card = (
            "📌 Пересланный пост в Редакции — разрешить как оплаченную рекламу?\n"
            f"{author_line}\n\n"
            f"📝 Текст:\n{preview}"
        )
        atts: list[Any] = [kb.as_markup()]
        await bot.send_message(chat_id=chat_id, text=card, attachments=atts)
        action_logger.info(
            "EDITORIAL_FORWARD_CARD author_id=%s author=%r text=%r",
            fwd_uid,
            fwd_name,
            _log_snippet(fwd_text),
        )

    def _is_editorial_chat(self, chat_id: int | None) -> bool:
        return (
            self.config.editorial_chat_id is not None
            and chat_id is not None
            and chat_id == self.config.editorial_chat_id
        )

    async def _resolve_chat_title(self, bot: Bot, chat_id: int, event_chat: Any = None) -> str:
        title = getattr(event_chat, "title", None) if event_chat is not None else None
        if title:
            self._chat_titles[chat_id] = str(title)
            self.storage.upsert_known_chat(chat_id, str(title))
            return str(title)

        if chat_id in self._chat_titles:
            return self._chat_titles[chat_id]

        try:
            chat_obj = await bot.get_chat_by_id(chat_id)
            fetched_title = getattr(chat_obj, "title", None)
            if fetched_title:
                self._chat_titles[chat_id] = str(fetched_title)
                self.storage.upsert_known_chat(chat_id, str(fetched_title))
                return str(fetched_title)
        except Exception as exc:
            logger.debug("Не удалось получить название чата %s: %s", chat_id, exc)

        fallback = f"Чат {chat_id}"
        self.storage.upsert_known_chat(chat_id, fallback)
        return fallback

    def _apply_policy_update(self, target_chat_id: int | None, mutator: Any) -> str:
        if target_chat_id is not None:
            policy = self.storage.get_policy(target_chat_id)
            mutator(policy)
            self.storage.save_policy(policy)
            return f"чат {target_chat_id}"

        ids = self.storage.list_all_policy_chat_ids()
        for cid in ids:
            policy = self.storage.get_policy(cid)
            mutator(policy)
            self.storage.save_policy(policy)
        return f"все чаты ({len(ids) - 1} шт. + по умолчанию)"

    async def send_quality_report(self, bot: Bot, *, days: int = 7) -> None:
        editorial_id = self.config.editorial_chat_id
        if editorial_id is None:
            return
        report = self.storage.get_quality_report(days=days)
        text = format_quality_report(report)
        try:
            await bot.send_message(chat_id=editorial_id, text=text)
            action_logger.info("QUALITY_REPORT_SENT days=%s deletions=%s", days, report["deletions_total"])
        except Exception as exc:
            logger.warning("QUALITY_REPORT_FAILED err=%s", exc)

    async def handle_user_added(self, event: UserAdded) -> None:
        """Отслеживает вступление участников: проверяет Local CAS, песочницу и анти-рейд."""
        chat_id = event.chat_id
        user = event.user
        bot = event.bot
        if self._is_editorial_chat(chat_id) or bot is None:
            return
        if bot.me is not None and user.user_id == bot.me.user_id:
            return

        chat_title = await self._resolve_chat_title(bot, chat_id, getattr(event, "chat", None))
        policy = self.storage.get_policy(chat_id)
        if not policy.enabled:
            return

        cas_entry = self.storage.is_cas_banned(user.user_id)
        if cas_entry is not None and policy.cas_auto_kick:
            try:
                await bot.kick_chat_member(chat_id=chat_id, user_id=user.user_id, block=policy.block_on_kick)
                action_logger.info(
                    "CAS_JOIN_KICK chat=%s (%r) user=%s reason=%r",
                    chat_id,
                    chat_title,
                    user.user_id,
                    cas_entry.reason,
                )
                if self.config.editorial_chat_id:
                    await bot.send_message(
                        chat_id=self.config.editorial_chat_id,
                        text=(
                            f"🚨 Local CAS: пользователь {user.first_name} (id={user.user_id}) "
                            f"автоматически исключён при входе в «{chat_title}» ({chat_id}).\n"
                            f"Причина в базе: {cas_entry.reason}"
                        ),
                    )
                return
            except Exception as exc:
                logger.warning("CAS_JOIN_KICK_FAILED chat=%s user=%s err=%s", chat_id, user.user_id, exc)

        raid_triggered = self.behavior.on_user_joined(chat_id, user.user_id, policy)
        action_logger.info(
            "USER_JOINED chat=%s (%r) user=%s raid_triggered=%s",
            chat_id,
            chat_title,
            user.user_id,
            raid_triggered,
        )
        if raid_triggered and self.config.editorial_chat_id:
            try:
                await bot.send_message(
                    chat_id=self.config.editorial_chat_id,
                    text=(
                        f"⚠️ Вспышка вступлений (АНТИ-РЕЙД) в чате «{chat_title}» ({chat_id})!\n"
                        f"Усиленный режим проверки включён на {policy.raid_duration_seconds} сек. "
                        f"Отключить вручную: /raid {chat_id} off"
                    ),
                )
            except Exception as exc:
                logger.warning("RAID_ALERT_FAILED chat=%s err=%s", chat_id, exc)

    async def handle_editorial_command(self, bot: Bot, message: Message) -> bool:
        """Обрабатывает команды исключительно из чата редакции."""
        text = (message.body.text or "").strip() if message.body else ""
        if not text.startswith("/"):
            return False

        sender = message.sender
        chat_id = message.recipient.chat_id
        if sender is None or chat_id is None:
            return True

        user_id = sender.user_id
        if not self._is_editorial_chat(chat_id):
            action_logger.info(
                "IGNORED_COMMAND chat_id=%s user_id=%s cmd=%r",
                chat_id,
                user_id,
                text[:80],
            )
            return True

        parts = text.split()
        raw_cmd = parts[0].split("@", 1)[0].lower()
        args = parts[1:]
        action_logger.info("EDITORIAL_COMMAND user_id=%s cmd=%r", user_id, text)

        if raw_cmd in ("/start", "/help"):
            kb = InlineKeyboardBuilder()
            kb.row(
                CallbackButton(
                    text="🎛️ Открыть пульт управления",
                    payload="ctrl:open:0",
                    intent=Intent.POSITIVE,
                )
            )
            help_atts: list[Any] = [kb.as_markup()]
            await bot.send_message(chat_id=chat_id, text=_format_help(), attachments=help_atts)
            return True

        if raw_cmd == "/ads":
            text_out, markup = self._render_paid_ads_view(0)
            await bot.send_message(chat_id=chat_id, text=text_out, attachments=[markup])
            return True

        if raw_cmd in ("/panel", "/menu", "/settings"):
            target_cid, _ = _extract_optional_chat_id(args)
            panel_chat = target_cid if target_cid is not None else 0
            text_out, markup = await self._render_control_panel(bot, panel_chat)
            await bot.send_message(chat_id=chat_id, text=text_out, attachments=[markup])
            return True

        if raw_cmd == "/news":
            sub = args[0].lower() if args else ""
            if sub in ("on", "1", "вкл"):
                self.storage.set_news_enabled(True)
                await bot.send_message(chat_id=chat_id, text="✅ Автопересылка новостей из канала включена.")
                return True
            if sub in ("off", "0", "выкл"):
                self.storage.set_news_enabled(False)
                await bot.send_message(chat_id=chat_id, text="⏸️ Автопересылка новостей из канала выключена.")
                return True
            if sub == "sync":
                fetched = await self.news_forwarder.sync_and_evaluate(bot, force=True)
                text_out, markup = self._render_news_view(0)
                await bot.send_message(
                    chat_id=chat_id,
                    text=f"🔄 Канал проверен (обновлено постов: {fetched}).\n\n{text_out}",
                    attachments=[markup],
                )
                return True
            if sub == "now":
                sent_items = await self.news_forwarder.run_tick(bot, sync_channel=True, force_send=True)
                titles = {c.chat_id: c.title for c in self.storage.list_known_chats()}
                titles.update(self._chat_titles)
                await bot.send_message(
                    chat_id=chat_id,
                    text=format_forwarded_items_summary(sent_items, chat_titles=titles),
                )
                return True
            text_out, markup = self._render_news_view(0)
            await bot.send_message(chat_id=chat_id, text=text_out, attachments=[markup])
            return True

        if raw_cmd == "/chats":
            chats = self.storage.list_known_chats()
            if not chats:
                await bot.send_message(chat_id=chat_id, text="Пока нет зафиксированных модерируемых чатов.")
                return True
            lines = ["📋 Модерируемые чаты:"]
            for c in chats:
                raid_tag = " [АНТИ-РЕЙД]" if self.behavior.is_raid_active(c.chat_id) else ""
                lines.append(f"• {c.title} — `{c.chat_id}`{raid_tag}")
            await bot.send_message(chat_id=chat_id, text="\n".join(lines))
            return True

        if raw_cmd == "/metrics":
            days = 7
            if args and args[0].isdigit():
                days = max(1, min(365, int(args[0])))
            await self.send_quality_report(bot, days=days)
            return True

        if raw_cmd == "/learn_stats":
            fb = self.storage.get_feedback_stats()
            await bot.send_message(
                chat_id=chat_id,
                text=(
                    f"🧠 Самообучение фильтра от редакции:\n"
                    f"• Всего размечено: {fb['total']}\n"
                    f"• Подтверждено (реклама/спам): {fb['block']}\n"
                    f"• Исправлено (ошибочное удаление): {fb['allow']}\n"
                    f"• Локальный ML авто-порог активен: {'да' if self.ml_engine.has_sufficient_feedback else 'пока собираем базу (нужно ≥10+10)'}"
                ),
            )
            return True

        if raw_cmd == "/cas" and args:
            sub = args[0].lower()
            if sub == "list":
                bans = self.storage.list_cas_bans(limit=25)
                if not bans:
                    await bot.send_message(chat_id=chat_id, text="Local CAS список пуст.")
                else:
                    lines = ["🚫 Межчатовый чёрный список (Local CAS):"]
                    for b in bans:
                        lines.append(f"• user_id={b.user_id} — {b.reason}")
                    await bot.send_message(chat_id=chat_id, text="\n".join(lines))
                return True
            if sub == "add" and len(args) >= 2 and args[1].lstrip("-").isdigit():
                target_uid = int(args[1])
                reason = " ".join(args[2:]).strip() or "добавлен редакцией в Local CAS"
                self.storage.add_cas_ban(target_uid, reason=reason, added_by=user_id)
                await bot.send_message(chat_id=chat_id, text=f"🚫 Пользователь {target_uid} добавлен в Local CAS.")
                return True
            if sub in ("del", "rm", "remove") and len(args) >= 2 and args[1].lstrip("-").isdigit():
                target_uid = int(args[1])
                removed = self.storage.remove_cas_ban(target_uid)
                reply = f"🗑️ Пользователь {target_uid} удалён из Local CAS." if removed else "ℹ️ Не найден в Local CAS."
                await bot.send_message(chat_id=chat_id, text=reply)
                return True
            await bot.send_message(chat_id=chat_id, text="Формат: /cas add|del|list <user_id> [причина]")
            return True

        target_chat_id, rest_args = _extract_optional_chat_id(args)
        scope_chat = target_chat_id if target_chat_id is not None else 0

        if raw_cmd == "/status":
            policy = self.storage.get_policy(scope_chat)
            title = "Все чаты (по умолчанию)" if scope_chat == 0 else await self._resolve_chat_title(bot, scope_chat)
            stats = self.storage.get_stats(None if scope_chat == 0 else scope_chat)
            bw_cnt = len(self.storage.list_banwords(scope_chat))
            wl_cnt = len(self.storage.list_whitelist_domains(scope_chat))
            fb_stats = self.storage.get_feedback_stats()
            cas_cnt = len(self.storage.list_cas_bans(limit=1000))
            raid_active = self.behavior.is_raid_active(scope_chat) if scope_chat != 0 else False
            await bot.send_message(
                chat_id=chat_id,
                text=_format_status(
                    policy,
                    title,
                    stats,
                    bw_cnt,
                    wl_cnt,
                    self.llm_classifier.is_configured,
                    fb_stats,
                    cas_cnt,
                    raid_active,
                ),
            )
            return True

        if raw_cmd == "/raid" and rest_args:
            val = rest_args[0].lower()
            target_ids = [target_chat_id] if target_chat_id is not None else [c.chat_id for c in self.storage.list_known_chats()]
            if val in ("on", "1", "вкл"):
                for cid in target_ids:
                    p = self.storage.get_policy(cid)
                    self.behavior.set_raid_mode(cid, True, p.raid_duration_seconds)
                await bot.send_message(chat_id=chat_id, text=f"⚠️ Режим АНТИ-РЕЙД включён ({len(target_ids)} чат.).")
            elif val in ("off", "0", "выкл"):
                for cid in target_ids:
                    self.behavior.set_raid_mode(cid, False)
                await bot.send_message(chat_id=chat_id, text=f"✅ Режим АНТИ-РЕЙД выключен ({len(target_ids)} чат.).")
            return True

        if raw_cmd == "/mod" and rest_args:
            val = rest_args[0].lower()
            if val in ("on", "1", "вкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "enabled", True))
                await bot.send_message(chat_id=chat_id, text=f"✅ Модерация включена ({scope}).")
            elif val in ("off", "0", "выкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "enabled", False))
                await bot.send_message(chat_id=chat_id, text=f"⏸️ Модерация выключена ({scope}).")
            return True

        if raw_cmd == "/llm" and rest_args:
            mode = rest_args[0].lower()
            if mode in ("smart", "all", "off"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "llm_mode", mode))
                await bot.send_message(chat_id=chat_id, text=f"✅ Режим DeepSeek: {mode} ({scope}).")
            else:
                await bot.send_message(chat_id=chat_id, text="Доступные режимы: smart, all, off")
            return True

        if raw_cmd == "/ml" and rest_args:
            val = rest_args[0].lower()
            if val in ("on", "1", "вкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "enable_local_ml", True))
                await bot.send_message(chat_id=chat_id, text=f"✅ Локальный ML-фильтр включён ({scope}).")
            elif val in ("off", "0", "выкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "enable_local_ml", False))
                await bot.send_message(chat_id=chat_id, text=f"⏸️ Локальный ML-фильтр выключен ({scope}).")
            return True

        if raw_cmd == "/ocr" and rest_args:
            val = rest_args[0].lower()
            if val in ("on", "1", "вкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "enable_ocr", True))
                await bot.send_message(chat_id=chat_id, text=f"✅ Локальный OCR на фото включён ({scope}).")
            elif val in ("off", "0", "выкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "enable_ocr", False))
                await bot.send_message(chat_id=chat_id, text=f"⏸️ Локальный OCR на фото выключен ({scope}).")
            return True

        if raw_cmd == "/private" and rest_args:
            val = rest_args[0].lower()
            if val in ("on", "1", "вкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "allow_private_ads", True))
                await bot.send_message(chat_id=chat_id, text=f"✅ Частные объявления разрешены ({scope}).")
            elif val in ("off", "0", "выкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "allow_private_ads", False))
                await bot.send_message(chat_id=chat_id, text=f"🚫 Частные объявления запрещены ({scope}).")
            return True

        if raw_cmd == "/links" and rest_args:
            val = rest_args[0].lower()
            if val in ("on", "1", "вкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "block_links", True))
                await bot.send_message(chat_id=chat_id, text=f"✅ Блокировка ссылок включена ({scope}).")
            elif val in ("off", "0", "выкл"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "block_links", False))
                await bot.send_message(chat_id=chat_id, text=f"ℹ️ Блокировка ссылок выключена ({scope}).")
            return True

        if raw_cmd in ("/marketplaces", "/ozon_wb") and rest_args:
            val = rest_args[0].lower()
            if val in ("on", "1", "вкл"):
                scope = self._apply_policy_update(
                    target_chat_id, lambda p: setattr(p, "allow_marketplace_links", True)
                )
                await bot.send_message(
                    chat_id=chat_id,
                    text=f"✅ Ссылки Ozon/Wildberries разрешены для рекомендаций ({scope}).",
                )
            elif val in ("off", "0", "выкл"):
                scope = self._apply_policy_update(
                    target_chat_id, lambda p: setattr(p, "allow_marketplace_links", False)
                )
                await bot.send_message(
                    chat_id=chat_id,
                    text=f"🚫 Ссылки Ozon/Wildberries блокируются как обычные ссылки ({scope}).",
                )
            return True

        if raw_cmd == "/forwards" and rest_args:
            val = rest_args[0].lower()
            if val in ("on", "1", "вкл"):
                scope = self._apply_policy_update(
                    target_chat_id, lambda p: setattr(p, "block_forwards_with_ads", True)
                )
                await bot.send_message(chat_id=chat_id, text=f"✅ Проверка репостов включена ({scope}).")
            elif val in ("off", "0", "выкл"):
                scope = self._apply_policy_update(
                    target_chat_id, lambda p: setattr(p, "block_forwards_with_ads", False)
                )
                await bot.send_message(chat_id=chat_id, text=f"ℹ️ Проверка репостов выключена ({scope}).")
            return True

        if raw_cmd == "/strictness" and rest_args:
            level = rest_args[0].lower()
            if level in ("low", "medium", "high"):
                scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "ad_strictness", level))
                await bot.send_message(chat_id=chat_id, text=f"✅ Строгость правил: {level} ({scope}).")
            else:
                await bot.send_message(chat_id=chat_id, text="Доступные уровни: low, medium, high")
            return True

        if raw_cmd == "/flood" and len(rest_args) >= 2:
            try:
                max_msgs = int(rest_args[0])
                window_sec = int(rest_args[1])
                if max_msgs < 1 or window_sec < 1:
                    raise ValueError
            except ValueError:
                await bot.send_message(chat_id=chat_id, text="Формат: /flood <сообщений> <секунд>")
                return True

            def _upd_flood(p: ChatPolicy) -> None:
                p.flood_max_messages = max_msgs
                p.flood_window_seconds = window_sec

            scope = self._apply_policy_update(target_chat_id, _upd_flood)
            await bot.send_message(
                chat_id=chat_id,
                text=f"✅ Антифлуд: {max_msgs} сообщ. за {window_sec} сек. ({scope}).",
            )
            return True

        if raw_cmd == "/sandbox" and len(rest_args) >= 2:
            try:
                hours = int(rest_args[0])
                msgs = int(rest_args[1])
                if hours < 0 or msgs < 0:
                    raise ValueError
            except ValueError:
                await bot.send_message(chat_id=chat_id, text="Формат: /sandbox <часов> <сообщений> (0 0 = выкл)")
                return True

            def _upd_sb(p: ChatPolicy) -> None:
                p.sandbox_hours = hours
                p.sandbox_messages = msgs

            scope = self._apply_policy_update(target_chat_id, _upd_sb)
            await bot.send_message(
                chat_id=chat_id,
                text=f"✅ Песочница новичков: {hours} ч. / {msgs} сообщ. ({scope}).",
            )
            return True

        if raw_cmd == "/crosschat" and len(rest_args) >= 2:
            try:
                chats_cnt = int(rest_args[0])
                window_sec = int(rest_args[1])
                if chats_cnt < 0 or window_sec < 0:
                    raise ValueError
            except ValueError:
                await bot.send_message(chat_id=chat_id, text="Формат: /crosschat <чатов> <секунд> (0 0 = выкл)")
                return True

            def _upd_cc(p: ChatPolicy) -> None:
                p.cross_chat_threshold = chats_cnt
                p.cross_chat_window_seconds = window_sec

            scope = self._apply_policy_update(target_chat_id, _upd_cc)
            await bot.send_message(
                chat_id=chat_id,
                text=f"✅ Кросс-чат фильтр: от {chats_cnt} чатов за {window_sec} сек. ({scope}).",
            )
            return True

        if raw_cmd == "/kick_after" and rest_args:
            try:
                n = int(rest_args[0])
                if n < 0:
                    raise ValueError
            except ValueError:
                await bot.send_message(chat_id=chat_id, text="Формат: /kick_after <N> (0 = не кикать)")
                return True
            scope = self._apply_policy_update(target_chat_id, lambda p: setattr(p, "strikes_to_kick", n))
            msg = "Авто-кик отключён" if n == 0 else f"Авто-кик после {n} нарушений"
            await bot.send_message(chat_id=chat_id, text=f"✅ {msg} ({scope}).")
            return True

        if raw_cmd == "/banword" and rest_args:
            sub = rest_args[0].lower()
            phrase = " ".join(rest_args[1:]).strip()
            if sub == "list":
                words = self.storage.list_banwords(scope_chat)
                body = ", ".join(words) if words else "список пуст"
                await bot.send_message(chat_id=chat_id, text=f"🚫 Стоп-слова: {body}")
            elif sub == "add" and phrase:
                added = self.storage.add_banword(scope_chat, phrase)
                reply = f"✅ Добавлено стоп-слово: «{phrase.lower()}»" if added else "ℹ️ Уже есть в списке."
                await bot.send_message(chat_id=chat_id, text=reply)
            elif sub in ("del", "rm", "remove") and phrase:
                removed = self.storage.remove_banword(scope_chat, phrase)
                reply = f"🗑️ Удалено стоп-слово: «{phrase.lower()}»" if removed else "ℹ️ Не найдено в списке."
                await bot.send_message(chat_id=chat_id, text=reply)
            else:
                await bot.send_message(chat_id=chat_id, text="Формат: /banword add|del|list <фраза>")
            return True

        if raw_cmd == "/whitelist" and rest_args:
            sub = rest_args[0].lower()
            domain = rest_args[1] if len(rest_args) > 1 else ""
            if sub == "list":
                domains = self.storage.list_whitelist_domains(scope_chat)
                body = ", ".join(domains) if domains else "список пуст"
                await bot.send_message(chat_id=chat_id, text=f"🌐 Разрешённые домены: {body}")
            elif sub == "add" and domain:
                added = self.storage.add_whitelist_domain(scope_chat, domain)
                reply = f"✅ Домен добавлен: {domain.lower()}" if added else "ℹ️ Уже есть в списке."
                await bot.send_message(chat_id=chat_id, text=reply)
            elif sub in ("del", "rm", "remove") and domain:
                removed = self.storage.remove_whitelist_domain(scope_chat, domain)
                reply = f"🗑️ Домен удалён: {domain.lower()}" if removed else "ℹ️ Не найден в списке."
                await bot.send_message(chat_id=chat_id, text=reply)
            else:
                await bot.send_message(chat_id=chat_id, text="Формат: /whitelist add|del|list <домен>")
            return True

        if raw_cmd in ("/exempt", "/allow_ad"):
            ex_chat_id, ex_args = _extract_negative_chat_id(args)
            ex_scope = ex_chat_id if ex_chat_id is not None else 0
            if not ex_args or ex_args[0].lower() == "list":
                entries_ex = self.storage.list_exempt_users(None if ex_scope == 0 else ex_scope, limit=30)
                if not entries_ex:
                    await bot.send_message(chat_id=chat_id, text="Список разрешённых пользователей/рекламодателей пуст.")
                else:
                    lines = ["🤝 Разрешённые пользователи (любая реклама без удаления):"]
                    for ex in entries_ex:
                        scope_lbl = "все чаты" if ex.chat_id == 0 else f"чат {ex.chat_id}"
                        exp_lbl = self._format_expiry_label(ex.expires_at)
                        note_lbl = f" — {ex.note}" if ex.note else ""
                        lines.append(f"• user_id=`{ex.user_id}` ({scope_lbl}, {exp_lbl}){note_lbl}")
                    await bot.send_message(chat_id=chat_id, text="\n".join(lines))
                return True
            if ex_args[0].lower() in ("del", "rm", "remove") and len(ex_args) >= 2:
                try:
                    target_uid = int(ex_args[1])
                except ValueError:
                    await bot.send_message(chat_id=chat_id, text=f"Формат: {raw_cmd} del <user_id>")
                    return True
                removed = self.storage.remove_exempt_user(ex_scope, target_uid)
                reply = (
                    f"🗑️ Пользователь {target_uid} убран из разрешённых."
                    if removed
                    else "ℹ️ Пользователь не найден в списке."
                )
                await bot.send_message(chat_id=chat_id, text=reply)
                return True
            try:
                target_uid = int(ex_args[0])
            except ValueError:
                await bot.send_message(
                    chat_id=chat_id,
                    text=f"Формат: {raw_cmd} <user_id> [дней] [заметка] | list | del <user_id>",
                )
                return True
            days = 0
            note_parts = ex_args[1:]
            if note_parts and note_parts[0].isdigit():
                days = max(0, int(note_parts[0]))
                note_parts = note_parts[1:]
            note = " ".join(note_parts).strip()
            self.storage.add_exempt_user(
                ex_scope,
                target_uid,
                note=note,
                days=float(days),
                added_by=user_id,
            )
            dur_txt = f"на {days} дн." if days > 0 else "бессрочно"
            note_txt = f" ({note})" if note else ""
            await bot.send_message(
                chat_id=chat_id,
                text=f"✅ Пользователю {target_uid} разрешена реклама {dur_txt}{note_txt}.",
            )
            return True

        if raw_cmd == "/allow_post":
            post_chat_id, post_args = _extract_negative_chat_id(args)
            post_scope = post_chat_id if post_chat_id is not None else 0
            if not post_args or post_args[0].lower() == "list":
                rules = self.storage.list_allowed_ad_rules(None if post_scope == 0 else post_scope, limit=30)
                if not rules:
                    await bot.send_message(chat_id=chat_id, text="Список разрешённых рекламных постов/фраз пуст.")
                else:
                    lines = ["📌 Разрешённые рекламные посты и ключевые фразы:"]
                    for r in rules:
                        exp_lbl = self._format_expiry_label(r.expires_at)
                        lines.append(f"• #{r.id} [{exp_lbl}] «{r.pattern[:70]}»")
                    lines.append("\nУдалить: /allow_post del <id>")
                    await bot.send_message(chat_id=chat_id, text="\n".join(lines))
                return True
            if post_args[0].lower() in ("del", "rm", "remove") and len(post_args) >= 2 and post_args[1].isdigit():
                removed = self.storage.remove_allowed_ad_rule(int(post_args[1]))
                await bot.send_message(
                    chat_id=chat_id,
                    text="🗑️ Разрешение удалено." if removed else "ℹ️ Правило не найдено.",
                )
                return True
            days = 0
            phrase_parts = post_args
            if phrase_parts[0].isdigit() and len(phrase_parts) >= 2:
                days = max(0, int(phrase_parts[0]))
                phrase_parts = phrase_parts[1:]
            phrase = " ".join(phrase_parts).strip()
            if len(phrase) < 3:
                await bot.send_message(
                    chat_id=chat_id,
                    text="Формат: /allow_post [дней] <ключевая фраза или текст> | list | del <id>",
                )
                return True
            rule_id = self.storage.add_allowed_ad_rule(
                post_scope,
                phrase,
                note="добавлено командой",
                days=float(days),
                added_by=user_id,
            )
            dur_txt = f"на {days} дн." if days > 0 else "бессрочно"
            await bot.send_message(
                chat_id=chat_id,
                text=f"✅ Разрешённая реклама #{rule_id} добавлена {dur_txt}: «{phrase[:80]}»",
            )
            return True

        if raw_cmd == "/unexempt":
            unex_chat_id, unex_args = _extract_negative_chat_id(args)
            unex_scope = unex_chat_id if unex_chat_id is not None else 0
            if not unex_args:
                await bot.send_message(chat_id=chat_id, text="Формат: /unexempt <user_id>")
                return True
            try:
                target_uid = int(unex_args[0])
            except ValueError:
                await bot.send_message(chat_id=chat_id, text="Формат: /unexempt <user_id>")
                return True
            self.storage.remove_exempt_user(unex_scope, target_uid)
            await bot.send_message(chat_id=chat_id, text=f"🗑️ Пользователь {target_uid} убран из исключений.")
            return True

        if raw_cmd == "/logs":
            entries = self.storage.get_recent_logs(None if scope_chat == 0 else scope_chat, limit=10)
            if not entries:
                await bot.send_message(chat_id=chat_id, text="Пока нет зафиксированных нарушений.")
                return True
            lines = ["📝 Последние 10 срабатываний:"]
            for e in entries:
                dt = datetime.fromtimestamp(e.created_at).strftime("%d.%m %H:%M:%S")
                lines.append(f"• [{dt}] chat={e.chat_id} user={e.user_id} | {e.category}: {e.reason} -> {e.action}")
            await bot.send_message(chat_id=chat_id, text="\n".join(lines))
            return True

        return True

    async def process_message(
        self,
        bot: Bot,
        message: Message,
        timestamp_ms: int,
        *,
        is_edit: bool = False,
        event_chat: Any = None,
    ) -> None:
        """Многослойная воронка модерации (поведение -> медиа/URL -> правила -> ML -> DeepSeek)."""
        chat_type = message.recipient.chat_type
        chat_id = message.recipient.chat_id
        sender = message.sender

        if chat_type == ChatType.CHANNEL:
            if chat_id is not None and self.news_forwarder.is_source_channel(chat_id):
                await self.news_forwarder.on_channel_message(
                    bot,
                    message,
                    timestamp_ms,
                    is_edit=is_edit,
                )
            else:
                action_logger.info("IGNORED_CHANNEL_POST chat_id=%s", chat_id)
            return

        if chat_type != ChatType.CHAT:
            uid = sender.user_id if sender else None
            action_logger.info("IGNORED_DM user_id=%s chat_id=%s", uid, chat_id)
            return

        if chat_id is None:
            return

        if self._is_editorial_chat(chat_id):
            if not is_edit:
                handled = await self.handle_editorial_command(bot, message)
                if not handled:
                    await_exp = self._awaiting_ad_editor.get(chat_id, 0.0)
                    if await_exp > time.time():
                        await self._capture_paid_ad_draft(bot, message)
                    else:
                        await self._handle_editorial_forward(bot, message)
            return

        if not is_edit and message.body and (message.body.text or "").strip().startswith("/"):
            await self.handle_editorial_command(bot, message)
            return

        snapshot = build_snapshot(message, timestamp_ms)
        if snapshot is None:
            return

        if bot.me is not None and snapshot.user_id == bot.me.user_id:
            return

        chat_title = await self._resolve_chat_title(bot, snapshot.chat_id, event_chat)
        policy = self.storage.get_policy(snapshot.chat_id)
        if not policy.enabled:
            action_logger.info(
                "MESSAGE_SKIPPED reason=mod_disabled chat=%s (%r) user=%s mid=%s",
                snapshot.chat_id,
                chat_title,
                snapshot.user_id,
                snapshot.message_id,
            )
            return

        if self.storage.is_exempt_user(snapshot.chat_id, snapshot.user_id):
            action_logger.info(
                "MESSAGE_SKIPPED reason=exempt_user chat=%s (%r) user=%s mid=%s text=%r",
                snapshot.chat_id,
                chat_title,
                snapshot.user_id,
                snapshot.message_id,
                _log_snippet(snapshot.text),
            )
            return
        if policy.exempt_admins and await self.admin_cache.is_admin(bot, snapshot.chat_id, snapshot.user_id):
            action_logger.info(
                "MESSAGE_SKIPPED reason=chat_admin chat=%s (%r) user=%s mid=%s",
                snapshot.chat_id,
                chat_title,
                snapshot.user_id,
                snapshot.message_id,
            )
            return
        raw_precheck_text = " ".join(p for p in (snapshot.text, *snapshot.attachment_texts) if p).strip()
        if raw_precheck_text and self.storage.matches_allowed_ad(snapshot.chat_id, raw_precheck_text):
            action_logger.info(
                "MESSAGE_SKIPPED reason=allowed_ad chat=%s (%r) user=%s mid=%s text=%r",
                snapshot.chat_id,
                chat_title,
                snapshot.user_id,
                snapshot.message_id,
                _log_snippet(raw_precheck_text),
            )
            return

        downloaded_media: dict[str, bytes] = {}
        image_analyses: list[ImageAnalysis] = []

        async def _cached_fetch(url: str) -> bytes | None:
            if url in downloaded_media:
                return downloaded_media[url]
            try:
                raw = await bot.download_bytes(url)
            except Exception as exc:
                logger.debug("Ошибка скачивания фото %s: %s", url, exc)
                raw = None
            if raw:
                downloaded_media[url] = raw
            return raw

        # --- Слой 1: Local CAS ---
        cas_entry = self.storage.is_cas_banned(snapshot.user_id)
        if cas_entry is not None:
            decision = ModerationDecision(
                is_violation=True,
                category="ad",
                reason=f"в межчатовом чёрном списке CAS ({cas_entry.reason})",
                matched_rule="cas_banlist",
                score=10,
            )
            await self._enforce_and_report(
                bot=bot,
                message=message,
                snapshot=snapshot,
                chat_title=chat_title,
                policy=policy,
                decision=decision,
                downloaded_media=downloaded_media,
                force_kick=policy.cas_auto_kick,
            )
            return

        # --- Слой 2: Анализ изображений (pHash + QR + локальный OCR) ---
        image_phashes: list[str] = []
        qr_texts: list[str] = []
        qr_urls: list[str] = []
        ocr_texts: list[str] = []
        phash_all_allowed = False

        if snapshot.image_urls:
            allowed_count = 0
            for url in snapshot.image_urls[:3]:
                raw = await _cached_fetch(url)
                if not raw:
                    continue
                analysis = await self.media_analyzer.analyze(raw, enable_ocr=policy.enable_ocr)
                image_analyses.append(analysis)
                if analysis.phash:
                    image_phashes.append(analysis.phash)
                    ph_label = self.storage.match_image_phash(
                        analysis.phash, max_distance=policy.phash_distance
                    )
                    if ph_label == "block":
                        await self._enforce_and_report(
                            bot=bot,
                            message=message,
                            snapshot=snapshot,
                            chat_title=chat_title,
                            policy=policy,
                            decision=ModerationDecision(
                                is_violation=True,
                                category="ad",
                                reason="совпадение фото по pHash с ранее удалённой рекламой",
                                matched_rule="image_phash_block",
                                score=10,
                            ),
                            downloaded_media=downloaded_media,
                            image_phashes=tuple(image_phashes),
                            ocr_text=" ".join(ocr_texts),
                        )
                        return
                    if ph_label == "allow":
                        allowed_count += 1
                qr_texts.extend(analysis.qr_texts)
                qr_urls.extend(analysis.qr_urls)
                if analysis.ocr_text:
                    ocr_texts.append(analysis.ocr_text)
            phash_all_allowed = (
                bool(image_phashes)
                and allowed_count == len(image_phashes)
                and not snapshot.text.strip()
            )

        ocr_joined = " ".join(ocr_texts).strip()
        extra_texts = tuple([*ocr_texts, *qr_texts])

        # --- Слой 3: Раскрытие сокращателей и проверка репутации URL ---
        raw_urls = extract_urls(snapshot, extra_texts=extra_texts)
        for q_url in qr_urls:
            if q_url not in raw_urls:
                raw_urls.append(q_url)

        whitelist_domains = self.storage.list_whitelist_domains(snapshot.chat_id)
        effective_whitelist = (
            [*whitelist_domains, *MARKETPLACE_DOMAINS]
            if policy.allow_marketplace_links
            else whitelist_domains
        )
        resolved_urls: list[str] = list(raw_urls)
        if raw_urls and (policy.enable_unshorten or policy.enable_dnsbl):
            url_results = await self.url_checker.inspect_urls(
                raw_urls,
                enable_unshorten=policy.enable_unshorten,
                enable_dnsbl=policy.enable_dnsbl,
            )
            for res in url_results:
                if res.final_url and res.final_url not in resolved_urls:
                    resolved_urls.append(res.final_url)
                if res.is_malicious and not is_domain_whitelisted(res.final_domain, effective_whitelist):
                    await self._enforce_and_report(
                        bot=bot,
                        message=message,
                        snapshot=snapshot,
                        chat_title=chat_title,
                        policy=policy,
                        decision=ModerationDecision(
                            is_violation=True,
                            category="ad",
                            reason=res.reason,
                            matched_rule=res.threat_source or "malicious_url",
                            score=10,
                        ),
                        downloaded_media=downloaded_media,
                        image_phashes=tuple(image_phashes),
                        ocr_text=ocr_joined,
                    )
                    return

        # --- Слой 4: Проверка по кэшу одобренных редакцией примеров ---
        norm_text = strip_invisible(snapshot.text).lower()
        is_editor_approved = bool(norm_text) and (
            self.storage.is_approved_text(norm_text)
            or self.ml_engine.match_fuzzy_feedback(norm_text, self._feedback_cache, min_ratio=93) == "allow"
        )
        if phash_all_allowed:
            is_editor_approved = True

        decision = ModerationDecision(is_violation=False)
        banwords = self.storage.list_banwords(snapshot.chat_id)

        # --- Слой 5: Быстрые локальные правила (канал-конкурент блокируется даже при одобренном тексте) ---
        if matches_competitor_channel(
            snapshot, extra_urls=resolved_urls, extra_texts=extra_texts
        ):
            decision = ModerationDecision(
                is_violation=True,
                category="ad",
                reason="запрещённый сторонний канал (ДТП 38)",
                matched_rule="competitor_channel",
                score=10,
            )
        elif not is_editor_approved or banwords:
            decision = check_ad(
                snapshot,
                policy,
                custom_banwords=banwords,
                whitelist_domains=whitelist_domains,
                extra_urls=resolved_urls,
                extra_texts=extra_texts,
            )

        # --- Слой 6: Песочница новичков и Анти-рейд ---
        in_sandbox = self.behavior.is_in_sandbox(snapshot.chat_id, snapshot.user_id, policy)
        raid_active = self.behavior.is_raid_active(snapshot.chat_id)
        if not decision.is_violation and (in_sandbox or raid_active):
            sandbox_allowed = effective_whitelist if not raid_active else whitelist_domains
            disallowed_resolved = [
                u for u in resolved_urls if not is_domain_whitelisted(extract_domain(u), sandbox_allowed)
            ]
            if (
                not disallowed_resolved
                and policy.allow_marketplace_links
                and any(is_marketplace_seller_url(u) for u in resolved_urls)
            ):
                disallowed_resolved = resolved_urls
            if disallowed_resolved:
                decision = ModerationDecision(
                    is_violation=True,
                    category="ad",
                    reason="ссылка от нового участника / в режиме анти-рейда",
                    matched_rule="sandbox_or_raid_link",
                    score=8,
                )
            elif raid_active and in_sandbox and snapshot.is_forward:
                decision = ModerationDecision(
                    is_violation=True,
                    category="ad",
                    reason="пересылка от нового участника во время рейда",
                    matched_rule="raid_forward",
                    score=8,
                )

        # --- Слой 7: Антифлуд (точный и нечёткий) ---
        if not decision.is_violation and not is_edit:
            decision = self.flood_detector.check_flood(snapshot, policy)

        # --- Слой 8: Кросс-чат корреляция ---
        combined_text = " ".join(
            p for p in (snapshot.text, *snapshot.attachment_texts, *extra_texts) if p
        ).strip()
        if not decision.is_violation and combined_text and self.storage.matches_allowed_ad(snapshot.chat_id, combined_text):
            self.behavior.mark_clean_message(snapshot.chat_id, snapshot.user_id)
            action_logger.info(
                "MESSAGE_SKIPPED reason=allowed_ad_postproc chat=%s (%r) user=%s mid=%s text=%r",
                snapshot.chat_id,
                chat_title,
                snapshot.user_id,
                snapshot.message_id,
                _log_snippet(combined_text),
            )
            return

        phones = tuple(extract_phones(combined_text))
        domains = tuple(extract_domain(u) for u in resolved_urls if extract_domain(u))
        if not decision.is_violation and not is_editor_approved:
            decision = self.behavior.check_cross_chat(
                snapshot,
                policy,
                phones=phones,
                domains=domains,
                phashes=tuple(image_phashes),
                whitelist_domains=effective_whitelist,
            )

        # --- Слой 9: Локальный быстрый ML-классификатор ---
        ml_skip_llm = False
        ml_uncertain = False
        if (
            not decision.is_violation
            and not is_editor_approved
            and policy.enable_local_ml
            and len(combined_text) >= 12
        ):
            p_spam = self.ml_engine.predict_spam_probability(combined_text)
            if self.ml_engine.has_sufficient_feedback and p_spam >= policy.ml_block_threshold:
                decision = ModerationDecision(
                    is_violation=True,
                    category="ad",
                    reason=f"локальная ML-модель (вероятность рекламы {p_spam * 100:.0f}%)",
                    matched_rule="local_ml_ad",
                    score=9,
                )
            elif (
                p_spam <= policy.ml_allow_threshold
                and not snapshot.image_urls
                and not snapshot.is_forward
                and not resolved_urls
                and not in_sandbox
                and not raid_active
            ):
                ml_skip_llm = True
            elif self.ml_engine.has_sufficient_feedback and p_spam >= policy.ml_escalate_threshold:
                ml_uncertain = True

        # --- Слой 10: DeepSeek ML/Vision с RAG-поиском примеров и кэшем ---
        need_llm = (
            should_check_with_llm(snapshot, policy, extra_texts=extra_texts, extra_urls=resolved_urls)
            or in_sandbox
            or raid_active
            or ml_uncertain
        )
        llm_checked = False
        if (
            not decision.is_violation
            and not is_editor_approved
            and not ml_skip_llm
            and policy.llm_mode != "off"
            and self.llm_classifier.is_configured
            and need_llm
        ):
            llm_checked = True
            rag_examples = self.ml_engine.retrieve_similar_examples(combined_text, top_k=5)
            recent_ctx = (
                self._get_recent_context(snapshot.chat_id, snapshot.user_id, snapshot.timestamp)
                if (has_marketplace_url(resolved_urls) or snapshot.reply_to_text)
                else ()
            )
            decision = await self.llm_classifier.classify(
                snapshot,
                policy,
                image_fetcher=_cached_fetch,
                feedback_examples=rag_examples,
                image_phashes=image_phashes,
                ocr_text=ocr_joined,
                qr_texts=qr_texts,
                recent_chat_context=recent_ctx,
                in_sandbox=in_sandbox,
                extra_urls=resolved_urls,
                feedback_version=self._feedback_version,
            )

        if not decision.is_violation:
            self.behavior.mark_clean_message(snapshot.chat_id, snapshot.user_id)
            self.storage.record_news_engagement_hit(
                snapshot.chat_id,
                snapshot.user_id,
                snapshot.timestamp,
            )
            clean_txt = strip_invisible(snapshot.text)
            if clean_txt:
                self._recent_messages[snapshot.chat_id].append(
                    (snapshot.timestamp, snapshot.user_id, clean_txt[:220])
                )
            action_logger.info(
                "MESSAGE_ALLOWED chat=%s (%r) user=%s mid=%s edit=%s llm=%s imgs=%s urls=%s text=%r",
                snapshot.chat_id,
                chat_title,
                snapshot.user_id,
                snapshot.message_id,
                is_edit,
                llm_checked,
                len(snapshot.image_urls),
                len(resolved_urls),
                _log_snippet(snapshot.text or ocr_joined),
            )
            return

        await self._enforce_and_report(
            bot=bot,
            message=message,
            snapshot=snapshot,
            chat_title=chat_title,
            policy=policy,
            decision=decision,
            downloaded_media=downloaded_media,
            image_phashes=tuple(image_phashes),
            ocr_text=ocr_joined,
        )

    async def _save_incident_media(
        self,
        bot: Bot,
        snapshot: MessageSnapshot,
        downloaded_media: dict[str, bytes],
    ) -> tuple[tuple[str, ...], list[tuple[str, bytes]]]:
        saved_paths: list[str] = []
        media_buffers: list[tuple[str, bytes]] = []
        stamp = int(time.time() * 1000)

        for idx, url in enumerate(snapshot.image_urls[:3]):
            raw = downloaded_media.get(url)
            if raw is None:
                try:
                    raw = await bot.download_bytes(url)
                except Exception as exc:
                    logger.warning("Не удалось сохранить фото перед удалением (%s): %s", url, exc)
                    continue
            if not raw:
                continue
            mime = detect_image_mime(raw)
            ext = _MIME_TO_EXT.get(mime, "jpg")
            filename = f"inc_{stamp}_{abs(snapshot.chat_id)}_{idx}.{ext}"
            out_path = self.config.media_backup_dir / filename
            try:
                await asyncio.to_thread(_write_media_file_sync, out_path, raw)
                saved_paths.append(str(out_path))
                media_buffers.append((filename, raw))
            except Exception as exc:
                logger.warning("Не удалось записать файл медиа %s: %s", out_path, exc)

        return tuple(saved_paths), media_buffers

    async def _enforce_and_report(
        self,
        *,
        bot: Bot,
        message: Message,
        snapshot: MessageSnapshot,
        chat_title: str,
        policy: ChatPolicy,
        decision: ModerationDecision,
        downloaded_media: dict[str, bytes],
        image_phashes: tuple[str, ...] = (),
        ocr_text: str = "",
        force_kick: bool = False,
    ) -> None:
        media_paths, media_buffers = await self._save_incident_media(bot, snapshot, downloaded_media)

        action_taken = "deleted"
        try:
            await bot.delete_message(message_id=snapshot.message_id)
        except Exception as exc:
            logger.warning(
                "DELETE_FAILED chat=%s user=%s mid=%s err=%s",
                snapshot.chat_id,
                snapshot.user_id,
                snapshot.message_id,
                exc,
            )
            action_taken = "delete_failed"

        strikes = self.storage.record_strike(
            snapshot.chat_id,
            snapshot.user_id,
            decision.reason,
            policy.strike_ttl_hours,
            rule=decision.matched_rule,
        )
        hard_strikes = (
            self.storage.count_strikes_by_rules(
                snapshot.chat_id,
                snapshot.user_id,
                HARD_SPAM_RULES,
                policy.strike_ttl_hours,
            )
            if decision.matched_rule in HARD_SPAM_RULES
            else 0
        )

        should_hard_kick = (
            policy.hard_spam_strikes_to_kick > 0
            and decision.matched_rule in HARD_SPAM_RULES
            and hard_strikes >= policy.hard_spam_strikes_to_kick
        )
        if force_kick or (policy.strikes_to_kick > 0 and strikes >= policy.strikes_to_kick) or should_hard_kick:
            try:
                await bot.kick_chat_member(
                    chat_id=snapshot.chat_id,
                    user_id=snapshot.user_id,
                    block=policy.block_on_kick,
                )
                action_taken = f"{action_taken}+kicked"
                self.storage.reset_strikes(snapshot.chat_id, snapshot.user_id)
            except Exception as exc:
                logger.warning(
                    "AUTO_KICK_FAILED chat=%s user=%s err=%s",
                    snapshot.chat_id,
                    snapshot.user_id,
                    exc,
                )

        self.storage.log_action(
            chat_id=snapshot.chat_id,
            user_id=snapshot.user_id,
            category=decision.category,
            rule=decision.matched_rule,
            reason=decision.reason,
            action=action_taken,
        )
        action_logger.info(
            "MODERATION_ACTION chat=%s (%r) user=%s mid=%s [%s/%s]: %s -> %s (strikes=%s) text=%r",
            snapshot.chat_id,
            chat_title,
            snapshot.user_id,
            snapshot.message_id,
            decision.category,
            decision.matched_rule,
            decision.reason,
            action_taken,
            strikes,
            _log_snippet(snapshot.text or ocr_text),
        )

        sender = message.sender
        full_name = " ".join(
            p for p in (getattr(sender, "first_name", ""), getattr(sender, "last_name", "")) if p
        ).strip() or "Пользователь"
        username = getattr(sender, "username", None) or ""
        att_text = " | ".join(t for t in snapshot.attachment_texts if t)

        incident_id = self.storage.create_incident(
            chat_id=snapshot.chat_id,
            chat_title=chat_title,
            user_id=snapshot.user_id,
            user_name=full_name,
            username=username,
            original_message_id=snapshot.message_id,
            text=snapshot.text,
            attachment_texts=att_text,
            markup_urls=snapshot.markup_urls,
            media_paths=media_paths,
            image_phashes=image_phashes,
            ocr_text=ocr_text,
            category=decision.category,
            matched_rule=decision.matched_rule,
            reason=decision.reason,
        )

        now_mono = time.monotonic()
        if (
            action_taken == "deleted"
            and decision.category == "ad"
            and decision.matched_rule != "competitor_channel"
        ):
            dm_key = (snapshot.chat_id, snapshot.user_id)
            last_dm = self._dm_pitch_cooldown.get(dm_key, 0.0)
            if now_mono - last_dm >= _WARN_COOLDOWN_SECONDS:
                self._dm_pitch_cooldown[dm_key] = now_mono
                dm_text = build_deletion_warning_text(
                    decision,
                    ad_contact=self.config.ad_contact,
                )
                try:
                    await bot.send_message(user_id=snapshot.user_id, text=dm_text)
                except Exception as dm_exc:
                    logger.debug(
                        "Не удалось отправить ЛС с тарифами пользователю %s: %s",
                        snapshot.user_id,
                        dm_exc,
                    )

        if (policy.warn_in_chat or decision.matched_rule in SOFT_WARN_RULES) and action_taken == "deleted":
            warn_key = (snapshot.chat_id, snapshot.user_id)
            last_warn = self._warn_cooldown.get(warn_key, 0.0)
            if now_mono - last_warn >= _WARN_COOLDOWN_SECONDS:
                self._warn_cooldown[warn_key] = now_mono
                warn_text = build_deletion_warning_text(
                    decision,
                    ad_contact=self.config.ad_contact,
                )
                asyncio.create_task(
                    self._send_temp_warning(
                        bot,
                        snapshot.chat_id,
                        warn_text,
                        max(5, policy.warn_autodelete_seconds),
                    )
                )

        editorial_id = self.config.editorial_chat_id
        if editorial_id is None:
            return

        dedup_key = (
            snapshot.chat_id,
            snapshot.user_id,
            decision.matched_rule,
            strip_invisible(snapshot.text or ocr_text).lower()[:120],
        )
        last_card_ts = self._recent_editorial_cards.get(dedup_key)
        if last_card_ts is not None and (now_mono - last_card_ts) < _EDITORIAL_DEDUP_SECONDS:
            action_logger.info(
                "EDITORIAL_REPORT_DEDUPED incident_id=%s chat=%s user=%s rule=%s",
                incident_id,
                snapshot.chat_id,
                snapshot.user_id,
                decision.matched_rule,
            )
            return
        self._recent_editorial_cards[dedup_key] = now_mono
        if len(self._recent_editorial_cards) > 500:
            cutoff_m = now_mono - _EDITORIAL_DEDUP_SECONDS
            self._recent_editorial_cards = {
                k: v for k, v in self._recent_editorial_cards.items() if v >= cutoff_m
            }

        incident = self.storage.get_incident(incident_id)
        if incident is None:
            return

        card_text = format_incident_card(incident)
        attachments: list[Any] = [
            InputMediaBuffer(buffer=raw, filename=fname, type=UploadType.IMAGE)
            for fname, raw in media_buffers
        ]
        attachments.append(self._build_incident_keyboard(incident))

        try:
            sent = await bot.send_message(
                chat_id=editorial_id,
                text=card_text,
                attachments=attachments,
            )
            ed_mid = getattr(getattr(getattr(sent, "message", None), "body", None), "mid", None)
            if ed_mid:
                self.storage.set_incident_editorial_message(incident_id, str(ed_mid))
            action_logger.info(
                "EDITORIAL_REPORT_SENT incident_id=%s editorial_chat=%s ed_mid=%s",
                incident_id,
                editorial_id,
                ed_mid,
            )
        except Exception as exc:
            logger.error("EDITORIAL_REPORT_FAILED incident_id=%s err=%s", incident_id, exc)

    async def _send_temp_warning(
        self,
        bot: Bot,
        chat_id: int,
        text: str,
        delay_seconds: int,
    ) -> None:
        try:
            sent = await bot.send_message(chat_id=chat_id, text=text)
            warn_mid = getattr(getattr(getattr(sent, "message", None), "body", None), "mid", None)
            if warn_mid:
                await asyncio.sleep(delay_seconds)
                await bot.delete_message(message_id=str(warn_mid))
        except Exception as exc:
            logger.debug("TEMP_WARNING_FAILED chat=%s err=%s", chat_id, exc)

    def _build_incident_keyboard(self, incident: DeletedIncident) -> Any:
        wl_domains = self.storage.list_whitelist_domains(incident.chat_id)
        policy = self.storage.get_policy(incident.chat_id)
        domain_candidate = _extract_incident_whitelist_candidate(
            incident, wl_domains, allow_marketplace_links=policy.allow_marketplace_links
        )
        is_exempt = self.storage.is_exempt_user(incident.chat_id, incident.user_id)
        is_cas = self.storage.is_cas_banned(incident.user_id) is not None
        return build_editorial_keyboard(
            incident.id,
            chat_id=incident.chat_id,
            domain_to_whitelist=domain_candidate,
            is_exempt=is_exempt,
            is_cas_banned=is_cas,
        )

    async def _render_control_panel(self, bot: Bot, scope_chat: int = 0) -> tuple[str, Any]:
        """Формирует главное меню пульта управления ботом (по одной широкой кнопке в ряд)."""
        policy = self.storage.get_policy(scope_chat)
        known_chats = self.storage.list_known_chats()
        if scope_chat == 0:
            title = "Все чаты (по умолчанию)"
            raid_active = any(self.behavior.is_raid_active(c.chat_id) for c in known_chats)
        else:
            title = await self._resolve_chat_title(bot, scope_chat)
            raid_active = self.behavior.is_raid_active(scope_chat)

        stats = self.storage.get_stats(None if scope_chat == 0 else scope_chat)
        fb_stats = self.storage.get_feedback_stats()
        cas_cnt = len(self.storage.list_cas_bans(limit=1000))
        partners_cnt = len(self.storage.list_exempt_users(None if scope_chat == 0 else scope_chat, limit=200)) + len(
            self.storage.list_allowed_ad_rules(None if scope_chat == 0 else scope_chat, limit=200)
        )

        scope_line = "Все чаты" if scope_chat == 0 else title
        lines = [
            "🎛 Пульт управления ботом",
            f"📍 Чат: {scope_line}",
            "",
            f"🛡 Защита: {'ВКЛ' if policy.enabled else 'ВЫКЛ'} · "
            f"анти-рейд: {'ВКЛ' if raid_active else 'ВЫКЛ'}",
            f"🤖 Проверка ИИ: {_llm_mode_label(policy.llm_mode)} · "
            f"строгость: {_strictness_label(policy.ad_strictness)}",
        ]
        titles_map = {c.chat_id: c.title for c in known_chats}
        titles_map.update(self._chat_titles)
        news_badge = self.news_forwarder.get_summary_badge(chat_titles=titles_map)
        if news_badge["configured"]:
            news_state_txt = "ВКЛ" if news_badge["enabled"] else "ВЫКЛ"
            per_chat = news_badge.get("per_chat") or []
            if per_chat:
                breakdown = " · ".join(f"{lbl} {cnt}/{lim}" for lbl, cnt, lim in per_chat)
                lines.append(f"📰 Автоновости: {news_state_txt} · {breakdown}")
            else:
                lines.append(
                    f"📰 Автоновости: {news_state_txt} · сегодня {news_badge['sent_today']}/{news_badge['limit']}"
                )
        lines.append(
            f"🧹 Удалено: {stats['total']} "
            f"(реклама {stats['ad']}, флуд {stats['flood']}, кики {stats['kicked']})"
        )
        lines.append(f"🎓 Примеров в базе: {fb_stats['total']}")
        lines.append("")
        lines.append("Выберите раздел:")
        text_out = "\n".join(lines)

        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(
                text="📢 Оплаченная реклама",
                payload=f"ctrl:ads:{scope_chat}",
                intent=Intent.POSITIVE,
            )
        )
        kb.row(
            CallbackButton(
                text="🛡 Настройки фильтра",
                payload=f"ctrl:mod:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        if news_badge["configured"]:
            kb.row(
                CallbackButton(
                    text=f"📰 Автоновости ({news_badge['sent_today']}/{news_badge['limit']})",
                    payload=f"ctrl:news:{scope_chat}",
                    intent=Intent.DEFAULT,
                )
            )
        kb.row(
            CallbackButton(
                text=f"💬 Выбрать чат ({len(known_chats)})",
                payload=f"ctrl:chats:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text="📊 Отчёт и статистика",
                payload="ctrl:metrics:7",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text="📋 Последние удаления",
                payload=f"ctrl:logs:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"🚫 Чёрный список ({cas_cnt})",
                payload=f"ctrl:cas:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"🤝 Свои и реклама ({partners_cnt})",
                payload=f"ctrl:partners:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text="🌐 Сайты и стоп-слова",
                payload=f"ctrl:learn:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text="🔄 Обновить",
                payload=f"ctrl:panel:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        return text_out, kb.as_markup()

    async def _render_moderation_view(self, bot: Bot, scope_chat: int = 0) -> tuple[str, Any]:
        """Формирует раздел пульта «Модерация и правила»: по одной широкой кнопке в ряд."""
        policy = self.storage.get_policy(scope_chat)
        known_chats = self.storage.list_known_chats()
        if scope_chat == 0:
            title = "Все чаты"
            raid_active = any(self.behavior.is_raid_active(c.chat_id) for c in known_chats)
            raid_count = sum(1 for c in known_chats if self.behavior.is_raid_active(c.chat_id))
            scope_line = "Все чаты"
        else:
            title = await self._resolve_chat_title(bot, scope_chat)
            raid_active = self.behavior.is_raid_active(scope_chat)
            raid_count = 1 if raid_active else 0
            scope_line = title

        stats = self.storage.get_stats(None if scope_chat == 0 else scope_chat)
        bw_cnt = len(self.storage.list_banwords(scope_chat))
        wl_cnt = len(self.storage.list_whitelist_domains(scope_chat))
        llm_txt = _llm_mode_label(policy.llm_mode) if self.llm_classifier.is_configured else "выкл"
        kick_txt = "выкл" if policy.strikes_to_kick <= 0 else f"после {policy.strikes_to_kick} наруш."
        hard_kick_txt = (
            "выкл"
            if policy.hard_spam_strikes_to_kick <= 0
            else f"после {policy.hard_spam_strikes_to_kick} наруш."
        )
        lines = [
            "🛡 Настройки фильтра",
            f"📍 Чат: {scope_line}",
            "",
            f"• Защита: {'ВКЛ' if policy.enabled else 'ВЫКЛ'} · анти-рейд: {'ВКЛ' if raid_active else 'ВЫКЛ'}",
            f"• Проверка ИИ: {llm_txt} · строгость: {_strictness_label(policy.ad_strictness)}",
            f"• Авто-кик спамеров: {hard_kick_txt} · за всё подряд: {kick_txt}",
            f"• Авто-фильтр: {'ВКЛ' if policy.enable_local_ml else 'ВЫКЛ'} · текст на фото: {'ВКЛ' if policy.enable_ocr else 'ВЫКЛ'}",
            f"• Внешние ссылки: {'блок' if policy.block_links else 'можно'} · репосты: {'проверять' if policy.block_forwards_with_ads else 'игнор'}",
            f"• Ozon/WB: {'можно' if policy.allow_marketplace_links else 'блок'} · частные объявления: {'можно' if policy.allow_private_ads else 'блок'}",
            f"• Стоп-слов: {bw_cnt} · разрешённых сайтов: {wl_cnt}",
            f"• Удалено: {stats['total']} (реклама {stats['ad']}, флуд {stats['flood']}, кики {stats['kicked']})",
            "",
            "Нажмите кнопку, чтобы переключить:",
        ]
        text_out = "\n".join(lines)

        raid_label = (
            f"🚨 Анти-рейд: ВКЛ ({raid_count})" if scope_chat == 0 and raid_active
            else ("🚨 Анти-рейд: ВКЛ" if raid_active else "🛡 Анти-рейд: ВЫКЛ")
        )
        kick_label = (
            "👢 Авто-кик за всё: Выкл"
            if policy.strikes_to_kick <= 0
            else f"👢 Авто-кик за всё: после {policy.strikes_to_kick} наруш."
        )
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(
                text="✅ Защита: ВКЛ" if policy.enabled else "⛔ Защита: ВЫКЛ",
                payload=f"ctrl:tog_mod:{scope_chat}",
                intent=Intent.POSITIVE if policy.enabled else Intent.NEGATIVE,
            )
        )
        kb.row(
            CallbackButton(
                text=raid_label,
                payload=f"ctrl:tog_raid:{scope_chat}",
                intent=Intent.NEGATIVE if raid_active else Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"🤖 Проверка ИИ: {llm_txt}",
                payload=f"ctrl:cyc_llm:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"⚖️ Строгость: {_strictness_label(policy.ad_strictness)}",
                payload=f"ctrl:cyc_str:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"🔗 Внешние ссылки: {'Блок' if policy.block_links else 'Можно'}",
                payload=f"ctrl:tog_links:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"🛒 Ozon/WB: {'Можно' if policy.allow_marketplace_links else 'Блок'}",
                payload=f"ctrl:tog_mkt:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"🏷 Частные объявления: {'Можно' if policy.allow_private_ads else 'Блок'}",
                payload=f"ctrl:tog_priv:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"↪️ Репосты: {'Проверять' if policy.block_forwards_with_ads else 'Игнор'}",
                payload=f"ctrl:tog_fwd:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"🖼 Текст на фото: {'ВКЛ' if policy.enable_ocr else 'ВЫКЛ'}",
                payload=f"ctrl:tog_ocr:{scope_chat}",
                intent=Intent.POSITIVE if policy.enable_ocr else Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=f"🧠 Авто-фильтр: {'ВКЛ' if policy.enable_local_ml else 'ВЫКЛ'}",
                payload=f"ctrl:tog_ml:{scope_chat}",
                intent=Intent.POSITIVE if policy.enable_local_ml else Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text=kick_label,
                payload=f"ctrl:cyc_kick:{scope_chat}",
                intent=Intent.DEFAULT,
            )
        )
        kb.row(
            CallbackButton(
                text="🔄 Обновить",
                payload=f"ctrl:mod:{scope_chat}",
                intent=Intent.DEFAULT,
            ),
            CallbackButton(
                text="◀️ В меню",
                payload=f"ctrl:panel:{scope_chat}",
                intent=Intent.DEFAULT,
            ),
        )
        return text_out, kb.as_markup()

    def _render_chats_picker(self, back_chat_id: int = 0) -> tuple[str, Any]:
        chats = self.storage.list_known_chats()
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(
                text="🌐 Все чаты сразу",
                payload="ctrl:panel:0",
                intent=Intent.POSITIVE,
            )
        )
        lines = ["💬 Выберите чат для настройки", "Нажмите на нужный чат:"]
        if not chats:
            lines.append("\nПока нет зафиксированных модерируемых чатов.")
        else:
            for c in chats[:10]:
                pol = self.storage.get_policy(c.chat_id)
                mod_icon = "🟢" if pol.enabled else "🔴"
                raid_tag = " 🚨" if self.behavior.is_raid_active(c.chat_id) else ""
                lines.append(f"• {mod_icon} {c.title}{raid_tag}")
                kb.row(
                    CallbackButton(
                        text=f"{mod_icon} {c.title[:32]}{raid_tag}",
                        payload=f"ctrl:panel:{c.chat_id}",
                        intent=Intent.DEFAULT,
                    )
                )
        kb.row(
            CallbackButton(
                text="◀️ В главное меню",
                payload=f"ctrl:panel:{back_chat_id}",
                intent=Intent.DEFAULT,
            )
        )
        return "\n".join(lines), kb.as_markup()

    def _render_metrics_view(self, days: int = 7) -> tuple[str, Any]:
        safe_days = 30 if days >= 30 else 7
        report = self.storage.get_quality_report(days=safe_days)
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(
                text="📅 7 дней" if safe_days != 7 else "📅 7 дней ✓",
                payload="ctrl:metrics:7",
                intent=Intent.POSITIVE if safe_days == 7 else Intent.DEFAULT,
            ),
            CallbackButton(
                text="📅 30 дней" if safe_days != 30 else "📅 30 дней ✓",
                payload="ctrl:metrics:30",
                intent=Intent.POSITIVE if safe_days == 30 else Intent.DEFAULT,
            ),
        )
        kb.row(
            CallbackButton(
                text="◀️ В главное меню",
                payload="ctrl:panel:0",
                intent=Intent.DEFAULT,
            )
        )
        return format_quality_report(report), kb.as_markup()

    def _render_logs_view(self, scope_chat: int = 0) -> tuple[str, Any]:
        entries = self.storage.get_recent_logs(None if scope_chat == 0 else scope_chat, limit=10)
        titles_map = {c.chat_id: c.title for c in self.storage.list_known_chats()}
        titles_map.update(self._chat_titles)
        action_labels = {
            "deleted": "удалено",
            "deleted+kicked": "удалено и бан",
            "editorial_kick": "бан редактором",
            "editorial_uncas": "снят бан",
            "editorial_restore": "возвращено",
            "feedback_allow": "ошибка",
            "feedback_block": "подтверждён спам",
            "editorial_exempt": "в «свои»",
            "editorial_unexempt": "снова проверять",
            "editorial_whitelist": "сайт разрешён",
        }
        if not entries:
            text_out = "📋 Последние удаления\nПока нет зафиксированных нарушений."
        else:
            lines = ["📋 Последние удаления (10 шт.):"]
            for e in entries:
                dt = datetime.fromtimestamp(e.created_at).strftime("%d.%m %H:%M")
                chat_lbl = titles_map.get(e.chat_id, f"Чат {e.chat_id}")
                act_lbl = action_labels.get(e.action, e.action)
                rule_lbl = _human_rule_label(e.rule) if e.rule else e.category
                lines.append(f"• {dt} · {chat_lbl} · {rule_lbl} → {act_lbl}")
            text_out = "\n".join(lines)
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(text="🔄 Обновить", payload=f"ctrl:logs:{scope_chat}", intent=Intent.DEFAULT),
            CallbackButton(text="◀️ В меню", payload=f"ctrl:panel:{scope_chat}", intent=Intent.DEFAULT),
        )
        return text_out, kb.as_markup()

    def _render_cas_view(self, scope_chat: int = 0) -> tuple[str, Any]:
        bans = self.storage.list_cas_bans(limit=15)
        if not bans:
            text_out = "🚫 Чёрный список спамеров пуст.\n\nДобавить вручную: /cas add <user_id> [причина]"
        else:
            lines = ["🚫 Чёрный список спамеров (показаны до 15):"]
            for b in bans:
                lines.append(f"• id={b.user_id} — {b.reason}")
            lines.append("\nДобавить или убрать: /cas add|del <user_id> [причина]")
            text_out = "\n".join(lines)
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(text="🔄 Обновить", payload=f"ctrl:cas:{scope_chat}", intent=Intent.DEFAULT),
            CallbackButton(text="◀️ В меню", payload=f"ctrl:panel:{scope_chat}", intent=Intent.DEFAULT),
        )
        return text_out, kb.as_markup()

    def _render_partners_view(self, scope_chat: int = 0) -> tuple[str, Any]:
        exempts = self.storage.list_exempt_users(None if scope_chat == 0 else scope_chat, limit=20)
        rules = self.storage.list_allowed_ad_rules(None if scope_chat == 0 else scope_chat, limit=20)
        lines = ["🤝 Свои люди и оплаченная реклама:"]
        if exempts:
            lines.append("\n👤 Разрешённые пользователи:")
            for ex in exempts:
                exp = self._format_expiry_label(ex.expires_at)
                note = f" — {ex.note}" if ex.note else ""
                scope_lbl = "все чаты" if ex.chat_id == 0 else f"чат {ex.chat_id}"
                lines.append(f"• `{ex.user_id}` ({scope_lbl}, {exp}){note}")
        else:
            lines.append("\n👤 Разрешённых пользователей пока нет.")

        if rules:
            lines.append("\n📌 Разрешённые посты / ключевые фразы:")
            for r in rules:
                exp = self._format_expiry_label(r.expires_at)
                lines.append(f"• #{r.id} [{exp}] «{r.pattern[:60]}»")
        else:
            lines.append("\n📌 Разрешённых постов/фраз пока нет.")

        lines.append(
            "\nУправление:\n"
            "• Перешлите рекламный пост сюда в Редакцию — появятся кнопки разрешения\n"
            "• /allow_ad <user_id> [дней] [заметка]\n"
            "• /allow_post [дней] <ключевая фраза>"
        )
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(text="🔄 Обновить", payload=f"ctrl:partners:{scope_chat}", intent=Intent.DEFAULT),
            CallbackButton(text="◀️ В меню", payload=f"ctrl:panel:{scope_chat}", intent=Intent.DEFAULT),
        )
        return "\n".join(lines), kb.as_markup()


    def _known_target_chat_ids(self) -> list[int]:
        if self.config.news_target_chat_ids:
            return list(self.config.news_target_chat_ids)
        return [c.chat_id for c in self.storage.list_known_chats()]

    def _chat_titles_map(self) -> dict[int, str]:
        titles = {c.chat_id: c.title for c in self.storage.list_known_chats()}
        titles.update(self._chat_titles)
        return titles

    def _render_paid_ads_view(self, back_chat_id: int = 0) -> tuple[str, Any]:
        titles = self._chat_titles_map()
        text_out = self.paid_ad_manager.format_ads_dashboard(chat_titles=titles, days=30)
        summary = self.storage.get_paid_ads_summary(days=30)
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(
                text="➕ Закинуть рекламу",
                payload="adpub:new:0",
                intent=Intent.POSITIVE,
            )
        )
        for camp in summary["active_campaigns"][:3]:
            kb.row(
                CallbackButton(
                    text=f"⏹ Остановить #{camp.id} ({camp.posts_sent}/{camp.total_posts})",
                    payload=f"adpub:cancel:{camp.id}",
                    intent=Intent.DEFAULT,
                )
            )
        kb.row(
            CallbackButton(
                text="🔄 Обновить",
                payload=f"ctrl:ads:{back_chat_id}",
                intent=Intent.DEFAULT,
            ),
            CallbackButton(
                text="◀️ В меню",
                payload=f"ctrl:panel:{back_chat_id}",
                intent=Intent.DEFAULT,
            ),
        )
        return text_out, kb.as_markup()

    def _render_ad_tariff_picker(self, draft_id: str, draft: dict[str, Any]) -> tuple[str, Any]:
        preview = (draft["text"][:300] + "…") if len(draft["text"]) > 300 else (draft["text"] or "(без текста)")
        img_cnt = len(draft["media_paths"])
        img_line = f"\n🖼️ Фото: {img_cnt} шт." if img_cnt else ""
        text_out = (
            "📢 Выберите тариф для этого поста:\n\n"
            f"{preview}{img_line}"
        )
        kb = InlineKeyboardBuilder()
        for code in TARIFF_ORDER:
            t = PAID_AD_TARIFFS[code]
            kb.row(
                CallbackButton(
                    text=t.short_title,
                    payload=f"adpub:tariff:{draft_id}:{code}",
                    intent=Intent.DEFAULT,
                )
            )
        kb.row(
            CallbackButton(
                text="❌ Отмена",
                payload=f"adpub:abort:{draft_id}",
                intent=Intent.NEGATIVE,
            )
        )
        return text_out, kb.as_markup()

    def _render_ad_chat_picker(self, draft_id: str, draft: dict[str, Any]) -> tuple[str, Any]:
        tariff = PAID_AD_TARIFFS[draft["tariff_code"]]
        all_chats = self._known_target_chat_ids()
        titles = self._chat_titles_map()
        selected: set[int] = draft["selected_chats"]
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(
                text="🌐 Все чаты сразу",
                payload=f"adpub:all:{draft_id}",
                intent=Intent.DEFAULT,
            )
        )
        for cid in all_chats:
            mark = "✅" if cid in selected else "⬜"
            short_title = titles.get(cid, f"Чат {cid}").replace("Автомобилисты | ", "")[:24]
            kb.row(
                CallbackButton(
                    text=f"{mark} {short_title}",
                    payload=f"adpub:chat:{draft_id}:{cid}",
                    intent=Intent.DEFAULT,
                )
            )
        kb.row(
            CallbackButton(
                text=f"🚀 Опубликовать ({len(selected)} чат.)",
                payload=f"adpub:go:{draft_id}",
                intent=Intent.POSITIVE,
            )
        )
        kb.row(
            CallbackButton(
                text="❌ Отмена",
                payload=f"adpub:abort:{draft_id}",
                intent=Intent.NEGATIVE,
            )
        )
        text_out = (
            f"📢 Куда публикуем?\n"
            f"• Тариф: {tariff.title} ({tariff.price_rub} ₽)\n"
            f"• Выбрано чатов: {len(selected)} из {len(all_chats)}"
        )
        return text_out, kb.as_markup()

    async def _download_ad_image(self, url: str) -> bytes | None:
        import aiohttp

        try:
            async with (
                aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as sess,
                sess.get(url) as resp,
            ):
                if resp.status == 200:
                    return await resp.read()
        except Exception as exc:
            logger.warning("PAID_AD_IMAGE_DOWNLOAD_FAILED url=%s err=%s", url, exc)
        return None

    async def _capture_paid_ad_draft(self, bot: Bot, message: Message) -> None:
        chat_id = message.recipient.chat_id
        if chat_id is None:
            return
        self._awaiting_ad_editor.pop(chat_id, None)

        linked_msg = getattr(message.link, "message", None) if message.link else None
        raw_text = (
            (message.body.text if message.body else None)
            or getattr(linked_msg, "text", None)
            or ""
        ).strip()

        image_urls: list[str] = []
        raw_atts = list(getattr(message.body, "attachments", None) or [])
        if linked_msg is not None:
            raw_atts.extend(getattr(linked_msg, "attachments", None) or [])
        for att in raw_atts:
            att_type = str(getattr(att, "type", "")).lower()
            payload_obj = getattr(att, "payload", None)
            url = getattr(payload_obj, "url", None) if payload_obj is not None else None
            if url and ("image" in att_type or "photo" in att_type):
                image_urls.append(str(url))

        media_paths: list[str] = []
        if image_urls:
            self.paid_ad_manager.media_dir.mkdir(parents=True, exist_ok=True)
            for idx, url in enumerate(image_urls[:4]):
                data = await self._download_ad_image(url)
                if not data:
                    continue
                fname = f"ad_{int(time.time())}_{idx}.jpg"
                out_path = self.paid_ad_manager.media_dir / fname
                await asyncio.to_thread(out_path.write_bytes, data)
                media_paths.append(str(out_path))

        if not raw_text and not media_paths:
            await bot.send_message(
                chat_id=chat_id,
                text="⚠️ В сообщении нет ни текста, ни фото. Нажмите «➕ Закинуть рекламу» и отправьте пост заново.",
            )
            return

        draft_id = secrets.token_hex(4)
        if len(self._ad_drafts) >= 50:
            oldest = next(iter(self._ad_drafts))
            self._ad_drafts.pop(oldest, None)
        user_id = message.sender.user_id if message.sender else None
        self._ad_drafts[draft_id] = {
            "text": raw_text,
            "media_paths": tuple(media_paths),
            "tariff_code": "single",
            "selected_chats": set(self._known_target_chat_ids()),
            "created_by": user_id,
        }
        text_out, markup = self._render_ad_tariff_picker(draft_id, self._ad_drafts[draft_id])
        await bot.send_message(chat_id=chat_id, text=text_out, attachments=[markup])

    async def _handle_adpub_callback(
        self,
        event: MessageCallback,
        bot: Bot,
        editorial_chat_id: int,
        parts: list[str],
        editor_id: int,
        editor_name: str,
    ) -> None:
        action = parts[1] if len(parts) > 1 else ""
        if action == "new":
            self._awaiting_ad_editor[editorial_chat_id] = time.time() + 600.0
            kb = InlineKeyboardBuilder()
            kb.row(CallbackButton(text="❌ Отмена", payload="adpub:abort:0", intent=Intent.NEGATIVE))
            await self._safe_callback_reply(
                event,
                editorial_chat_id,
                "Жду рекламный пост",
                "📢 Отправьте сюда готовый рекламный пост (текст, фото или перешлите сообщение).\n\nПосле этого выберите тариф и чаты.",
                new_attachments=[kb.as_markup()],
            )
            return

        if action == "abort":
            self._awaiting_ad_editor.pop(editorial_chat_id, None)
            draft_id = parts[2] if len(parts) > 2 else ""
            if draft_id and draft_id != "0":
                self._ad_drafts.pop(draft_id, None)
            await self._safe_callback_reply(
                event,
                editorial_chat_id,
                "Отменено",
                "❌ Публикация рекламы отменена.",
                new_attachments=[],
            )
            return

        if action == "cancel" and len(parts) >= 3:
            try:
                camp_id = int(parts[2])
            except ValueError:
                return
            ok = self.storage.cancel_paid_ad_campaign(camp_id)
            notice = f"Пакет #{camp_id} остановлен" if ok else "Пакет уже завершён"
            text_out, markup = self._render_paid_ads_view(0)
            await self._safe_callback_reply(
                event, editorial_chat_id, notice, text_out, new_attachments=[markup]
            )
            return

        if action == "tariff" and len(parts) == 4:
            draft_id, tariff_code = parts[2], parts[3]
            draft = self._ad_drafts.get(draft_id)
            if draft is None or tariff_code not in PAID_AD_TARIFFS:
                await self._safe_callback_reply(event, editorial_chat_id, "Черновик устарел. Нажмите «Закинуть рекламу» заново.")
                return
            draft["tariff_code"] = tariff_code
            draft["selected_chats"] = set(self._known_target_chat_ids())
            text_out, markup = self._render_ad_chat_picker(draft_id, draft)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Выберите чаты", text_out, new_attachments=[markup]
            )
            return

        if action == "all" and len(parts) >= 3:
            draft_id = parts[2]
            draft = self._ad_drafts.get(draft_id)
            if draft is None:
                await self._safe_callback_reply(event, editorial_chat_id, "Черновик устарел.")
                return
            draft["selected_chats"] = set(self._known_target_chat_ids())
            text_out, markup = self._render_ad_chat_picker(draft_id, draft)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Выбраны все чаты", text_out, new_attachments=[markup]
            )
            return

        if action == "chat" and len(parts) == 4:
            draft_id = parts[2]
            draft = self._ad_drafts.get(draft_id)
            if draft is None:
                await self._safe_callback_reply(event, editorial_chat_id, "Черновик устарел.")
                return
            try:
                cid = int(parts[3])
            except ValueError:
                return
            sel: set[int] = draft["selected_chats"]
            if cid in sel:
                sel.discard(cid)
            else:
                sel.add(cid)
            text_out, markup = self._render_ad_chat_picker(draft_id, draft)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Обновлено", text_out, new_attachments=[markup]
            )
            return

        if action == "go" and len(parts) >= 3:
            draft_id = parts[2]
            draft = self._ad_drafts.get(draft_id)
            if draft is None:
                await self._safe_callback_reply(event, editorial_chat_id, "Черновик устарел.")
                return
            selected = [cid for cid in self._known_target_chat_ids() if cid in draft["selected_chats"]]
            if not selected:
                await self._safe_callback_reply(event, editorial_chat_id, "Выберите хотя бы один чат.")
                return
            self._ad_drafts.pop(draft_id, None)
            tariff = PAID_AD_TARIFFS[draft["tariff_code"]]
            if draft["text"]:
                self.storage.add_allowed_ad_rule(
                    0,
                    draft["text"][:200],
                    note=f"оплачено: {tariff.title} ({tariff.price_rub} ₽)",
                    days=float(tariff.duration_days),
                    added_by=editor_id,
                )
            camp_id = self.storage.create_paid_ad_campaign(
                created_by=editor_id,
                tariff_code=tariff.code,
                tariff_title=tariff.title,
                price_rub=tariff.price_rub,
                text=draft["text"],
                media_paths=draft["media_paths"],
                target_chat_ids=tuple(selected),
                total_posts=tariff.total_posts,
                pin_hours=tariff.pin_hours,
                pin_count=tariff.pin_count,
                note=f"разместил: {editor_name}",
            )
            camp = self.storage.get_paid_ad_campaign(camp_id)
            if camp is None:
                await self._safe_callback_reply(event, editorial_chat_id, "Ошибка сохранения рекламы.")
                return
            titles = self._chat_titles_map()
            res = await self.paid_ad_manager.publish_campaign_post(bot, camp, chat_titles=titles)
            sent_names = ", ".join(titles.get(c, str(c)) for c in res["sent_chats"]) or "ни в один"
            lines = [
                f"✅ Реклама #{camp_id} опубликована ({tariff.title} — {tariff.price_rub} ₽)",
                f"• Чаты: {sent_names}",
                f"• Выход: {res['post_idx']} из {res['total_posts']}",
            ]
            if res["pinned_chats"]:
                unpin_str = (
                    datetime.fromtimestamp(res["unpin_at"]).strftime("%d.%m %H:%M")
                    if res["unpin_at"]
                    else ""
                )
                lines.append(f"• Закреплено до: {unpin_str}")
            if res["next_publish_at"]:
                next_str = datetime.fromtimestamp(res["next_publish_at"]).strftime("%d.%m %H:%M")
                lines.append(f"• Следующий автовыход: {next_str}")
            if res["failed_chats"]:
                lines.append(f"• Ошибок отправки: {len(res['failed_chats'])}")
            kb = InlineKeyboardBuilder()
            kb.row(
                CallbackButton(text="📢 Реклама", payload="ctrl:ads:0", intent=Intent.DEFAULT),
                CallbackButton(text="🎛 В меню", payload="ctrl:panel:0", intent=Intent.DEFAULT),
            )
            await self._safe_callback_reply(
                event,
                editorial_chat_id,
                f"Опубликовано ({len(res['sent_chats'])} чат.)",
                "\n".join(lines),
                new_attachments=[kb.as_markup()],
            )
            return

    def _render_news_view(self, back_chat_id: int = 0) -> tuple[str, Any]:
        titles = {c.chat_id: c.title for c in self.storage.list_known_chats()}
        titles.update(self._chat_titles)
        text_out = self.news_forwarder.format_status_report(chat_titles=titles)
        enabled = self.storage.is_news_enabled()
        kb = InlineKeyboardBuilder()
        if self.news_forwarder.is_configured:
            kb.row(
                CallbackButton(
                    text="🟢 Автоновости: ВКЛ" if enabled else "🔴 Автоновости: ВЫКЛ",
                    payload=f"ctrl:news_tog:{back_chat_id}",
                    intent=Intent.POSITIVE if enabled else Intent.NEGATIVE,
                )
            )
            kb.row(
                CallbackButton(
                    text="🔄 Проверить канал сейчас",
                    payload=f"ctrl:news_sync:{back_chat_id}",
                    intent=Intent.DEFAULT,
                )
            )
            kb.row(
                CallbackButton(
                    text="📤 Отправить новость сейчас",
                    payload=f"ctrl:news_now:{back_chat_id}",
                    intent=Intent.DEFAULT,
                )
            )
            kb.row(
                CallbackButton(
                    text="◀️ В меню",
                    payload=f"ctrl:panel:{back_chat_id}",
                    intent=Intent.DEFAULT,
                )
            )
        else:
            kb.row(
                CallbackButton(
                    text="◀️ В главное меню",
                    payload=f"ctrl:panel:{back_chat_id}",
                    intent=Intent.DEFAULT,
                )
            )
        return text_out, kb.as_markup()

    async def _handle_adperm_callback(
        self,
        event: MessageCallback,
        editorial_chat_id: int,
        kind: str,
        target_raw: str,
        days_raw: str,
        editor_id: int,
        editor_name: str,
    ) -> None:
        try:
            days = max(0, int(days_raw))
        except ValueError:
            return

        dur_txt = f"на {days} дн." if days > 0 else "бессрочно"
        ts_str = datetime.now().strftime("%d.%m %H:%M")

        if kind == "user":
            try:
                uid = int(target_raw)
            except ValueError:
                return
            self.storage.add_exempt_user(
                0,
                uid,
                note="оплаченная реклама (переслано в Редакцию)",
                days=float(days),
                added_by=editor_id,
            )
            notice = f"Реклама от {uid} разрешена {dur_txt}"
            text_out = f"✅ Пользователю `{uid}` разрешена любая реклама {dur_txt} ({editor_name}, {ts_str})."
            action_logger.info("ADPERM_USER_GRANTED uid=%s days=%s by_editor=%s (%r)", uid, days, editor_id, editor_name)
            await self._safe_callback_reply(event, editorial_chat_id, notice, text_out, new_attachments=[])
            return

        if kind == "post":
            draft = self._pending_forward_perms.get(target_raw)
            if not draft or not draft[2]:
                await self._safe_callback_reply(event, editorial_chat_id, "Черновик устарел, перешлите пост ещё раз.")
                return
            _, fwd_name, fwd_text = draft
            rule_id = self.storage.add_allowed_ad_rule(
                0,
                fwd_text,
                note=f"переслано: {fwd_name}",
                days=float(days),
                added_by=editor_id,
            )
            notice = f"Пост #{rule_id} разрешён {dur_txt}"
            text_out = (
                f"✅ Рекламный пост #{rule_id} разрешён {dur_txt} ({editor_name}, {ts_str}).\n"
                f"Фрагмент: «{fwd_text[:120]}»"
            )
            action_logger.info(
                "ADPERM_POST_GRANTED rule_id=%s days=%s by_editor=%s (%r) text=%r",
                rule_id,
                days,
                editor_id,
                editor_name,
                _log_snippet(fwd_text),
            )
            await self._safe_callback_reply(event, editorial_chat_id, notice, text_out, new_attachments=[])
            return

    def _render_learn_view(self, scope_chat: int = 0) -> tuple[str, Any]:
        fb = self.storage.get_feedback_stats()
        words = self.storage.list_banwords(scope_chat)
        domains = self.storage.list_whitelist_domains(scope_chat)
        words_preview = ", ".join(words[:20]) + ("…" if len(words) > 20 else "") if words else "список пуст"
        dom_preview = ", ".join(domains[:20]) + ("…" if len(domains) > 20 else "") if domains else "список пуст"
        text_out = (
            f"🌐 Белый список сайтов, стоп-слова и обучение\n"
            f"• Примеров в базе: {fb['total']} (спам: {fb['block']}, не спам: {fb['allow']})\n"
            f"• Авто-фильтр: {'работает' if self.ml_engine.has_sufficient_feedback else 'собираем примеры (нужно по 10 спам и не спам)'}\n\n"
            f"🚫 Стоп-слова ({len(words)}): {words_preview}\n"
            f"🌐 Разрешённые сайты ({len(domains)}): {dom_preview}\n\n"
            f"Добавить или убрать: /banword add|del <слово>, /whitelist add|del <сайт>"
        )
        kb = InlineKeyboardBuilder()
        kb.row(
            CallbackButton(text="🔄 Обновить", payload=f"ctrl:learn:{scope_chat}", intent=Intent.DEFAULT),
            CallbackButton(text="◀️ В меню", payload=f"ctrl:panel:{scope_chat}", intent=Intent.DEFAULT),
        )
        return text_out, kb.as_markup()

    async def _handle_control_callback(
        self,
        event: MessageCallback,
        bot: Bot,
        editorial_chat_id: int,
        action: str,
        target_raw: str,
        editor_name: str,
    ) -> None:
        try:
            target_id = int(target_raw)
        except ValueError:
            return

        if action == "open":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=open target=%s", editor_name, target_id)
            text_out, markup = await self._render_control_panel(bot, target_id)
            try:
                await bot.send_message(chat_id=editorial_chat_id, text=text_out, attachments=[markup])
                await self._safe_callback_reply(event, editorial_chat_id, "Пульт управления открыт")
            except Exception as exc:
                logger.warning("CONTROL_PANEL_OPEN_FAILED err=%s", exc)
                await self._safe_callback_reply(event, editorial_chat_id, f"Ошибка открытия пульта: {exc}")
            return

        if action == "mod":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=mod target=%s", editor_name, target_id)
            text_out, markup = await self._render_moderation_view(bot, target_id)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Модерация и правила", text_out, new_attachments=[markup]
            )
            return

        if action == "chats":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=chats target=%s", editor_name, target_id)
            text_out, markup = self._render_chats_picker(target_id)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Список чатов", text_out, new_attachments=[markup]
            )
            return

        if action == "metrics":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=metrics days=%s", editor_name, target_id)
            text_out, markup = self._render_metrics_view(target_id)
            await self._safe_callback_reply(
                event, editorial_chat_id, f"Метрики за {30 if target_id >= 30 else 7} дн.", text_out, new_attachments=[markup]
            )
            return

        if action == "logs":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=logs target=%s", editor_name, target_id)
            text_out, markup = self._render_logs_view(target_id)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Журнал срабатываний", text_out, new_attachments=[markup]
            )
            return

        if action == "cas":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=cas target=%s", editor_name, target_id)
            text_out, markup = self._render_cas_view(target_id)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Local CAS", text_out, new_attachments=[markup]
            )
            return

        if action == "ads":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=ads target=%s", editor_name, target_id)
            text_out, markup = self._render_paid_ads_view(target_id)
            await self._safe_callback_reply(event, editorial_chat_id, "Оплаченная реклама", text_out, new_attachments=[markup])
            return

        if action == "learn":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=learn target=%s", editor_name, target_id)
            text_out, markup = self._render_learn_view(target_id)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Обучение и списки", text_out, new_attachments=[markup]
            )
            return

        if action == "partners":
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=partners target=%s", editor_name, target_id)
            text_out, markup = self._render_partners_view(target_id)
            await self._safe_callback_reply(
                event, editorial_chat_id, "Разрешённая реклама", text_out, new_attachments=[markup]
            )
            return

        if action in ("news", "news_tog", "news_sync", "news_now"):
            action_logger.info("CONTROL_PANEL_ACTION editor=%r action=%s target=%s", editor_name, action, target_id)
            news_notice = "Автопересылка новостей"
            if action == "news_tog":
                new_state = not self.storage.is_news_enabled()
                self.storage.set_news_enabled(new_state)
                news_notice = f"Автопостинг {'включён' if new_state else 'выключен'}"
            elif action == "news_sync":
                fetched = await self.news_forwarder.sync_and_evaluate(bot, force=True)
                news_notice = f"Канал проверен ({fetched} постов)"
            elif action == "news_now":
                sent_items = await self.news_forwarder.run_tick(bot, sync_channel=True, force_send=True)
                news_notice = (
                    f"Переслано новостей: {len(sent_items)}!"
                    if sent_items
                    else "Подходящих новостей по городам пока нет"
                )
            text_out, markup = self._render_news_view(target_id)
            await self._safe_callback_reply(
                event, editorial_chat_id, news_notice, text_out, new_attachments=[markup]
            )
            return

        scope_arg = None if target_id == 0 else target_id
        policy = self.storage.get_policy(target_id)
        notice = "Обновлено"

        if action == "panel":
            notice = "Данные обновлены"
        elif action == "tog_mod":
            new_val = not policy.enabled
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "enabled", new_val))
            notice = f"Модерация {'включена' if new_val else 'выключена'}"
        elif action == "tog_mkt":
            new_val = not policy.allow_marketplace_links
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "allow_marketplace_links", new_val))
            notice = f"Ссылки Ozon/WB {'разрешены' if new_val else 'как обычные ссылки'}"
        elif action == "tog_raid":
            known_chats = self.storage.list_known_chats()
            target_cids = [c.chat_id for c in known_chats] if target_id == 0 else [target_id]
            if not target_cids:
                notice = "Нет известных модерируемых чатов"
            else:
                currently_active = any(self.behavior.is_raid_active(cid) for cid in target_cids)
                for cid in target_cids:
                    if currently_active:
                        self.behavior.set_raid_mode(cid, False)
                    else:
                        pol = self.storage.get_policy(cid)
                        self.behavior.set_raid_mode(cid, True, pol.raid_duration_seconds)
                notice = "Анти-рейд выключен" if currently_active else "Анти-рейд ВКЛЮЧЁН"
        elif action == "cyc_llm":
            next_mode = {"smart": "all", "all": "off", "off": "smart"}.get(policy.llm_mode, "smart")
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "llm_mode", next_mode))
            notice = f"Режим DeepSeek: {next_mode}"
        elif action == "cyc_str":
            next_str = {"low": "medium", "medium": "high", "high": "low"}.get(policy.ad_strictness, "medium")
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "ad_strictness", next_str))
            notice = f"Строгость правил: {next_str}"
        elif action == "tog_priv":
            new_val = not policy.allow_private_ads
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "allow_private_ads", new_val))
            notice = f"Частные объявления {'разрешены' if new_val else 'запрещены'}"
        elif action == "tog_links":
            new_val = not policy.block_links
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "block_links", new_val))
            notice = f"Блокировка ссылок {'включена' if new_val else 'выключена'}"
        elif action == "tog_fwd":
            new_val = not policy.block_forwards_with_ads
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "block_forwards_with_ads", new_val))
            notice = f"Проверка репостов {'включена' if new_val else 'выключена'}"
        elif action == "tog_ml":
            new_val = not policy.enable_local_ml
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "enable_local_ml", new_val))
            notice = f"Локальный ML {'включён' if new_val else 'выключен'}"
        elif action == "tog_ocr":
            new_val = not policy.enable_ocr
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "enable_ocr", new_val))
            notice = f"OCR/QR на фото {'включён' if new_val else 'выключен'}"
        elif action == "cyc_kick":
            next_kick = {0: 3, 3: 5, 5: 2, 2: 0}.get(policy.strikes_to_kick, 0)
            self._apply_policy_update(scope_arg, lambda p: setattr(p, "strikes_to_kick", next_kick))
            notice = "Авто-кик выключен" if next_kick == 0 else f"Авто-кик после {next_kick} нарушений"
        else:
            return

        action_logger.info("CONTROL_PANEL_ACTION editor=%r action=%s target=%s -> %s", editor_name, action, target_id, notice)
        if action == "panel":
            text_out, markup = await self._render_control_panel(bot, target_id)
        else:
            text_out, markup = await self._render_moderation_view(bot, target_id)
        await self._safe_callback_reply(
            event, editorial_chat_id, notice, text_out, new_attachments=[markup]
        )

    async def handle_callback(self, event: MessageCallback) -> None:
        """Обрабатывает нажатия кнопок под карточками инцидентов и в пульте управления в редакции."""
        bot = event.bot
        message = event.message
        chat_id = message.recipient.chat_id if message else None
        editor = event.callback.user
        editor_id = editor.user_id
        editor_name = editor.first_name

        if bot is None:
            return

        if not self._is_editorial_chat(chat_id) or chat_id is None:
            logger.warning(
                "IGNORED_CALLBACK chat_id=%s user_id=%s payload=%r",
                chat_id,
                editor_id,
                event.callback.payload,
            )
            return

        payload = (event.callback.payload or "").strip()
        parts: list[str] = [str(p) for p in payload.split(":")]
        if parts[0] == "adperm" and len(parts) == 4:
            await self._handle_adperm_callback(
                event, chat_id, parts[1], parts[2], parts[3], editor_id, editor_name
            )
            return
        if parts[0] == "adpub":
            await self._handle_adpub_callback(event, bot, chat_id, parts, editor_id, editor_name)
            return
        if len(parts) != 3:
            return

        prefix, action, target_raw = parts
        if prefix == "ctrl":
            await self._handle_control_callback(event, bot, chat_id, action, target_raw, editor_name)
            return

        if prefix != "mod":
            return

        try:
            incident_id = int(target_raw)
        except ValueError:
            return

        incident = self.storage.get_incident(incident_id)
        if incident is None:
            await self._safe_callback_reply(event, chat_id, "Инцидент не найден в базе.")
            return

        policy = self.storage.get_policy(incident.chat_id)
        ts_str = datetime.now().strftime("%d.%m %H:%M")

        if action == "kick":
            try:
                await bot.kick_chat_member(
                    chat_id=incident.chat_id,
                    user_id=incident.user_id,
                    block=policy.block_on_kick,
                )
                self.storage.add_cas_ban(
                    incident.user_id,
                    reason=f"удалён редактором: {incident.reason}",
                    added_by=editor_id,
                    source_chat_id=incident.chat_id,
                )
                self.storage.update_incident_status(incident_id, "kicked", editor_id)
                self.storage.log_action(
                    incident.chat_id,
                    incident.user_id,
                    incident.category,
                    incident.matched_rule,
                    "удалён редактором + Local CAS",
                    "editorial_kick",
                )
                action_logger.info(
                    "EDITORIAL_ACTION_KICK incident_id=%s chat=%s target_user=%s by_editor=%s (added to Local CAS)",
                    incident_id,
                    incident.chat_id,
                    incident.user_id,
                    editor_id,
                )
                status_line = f"🚫 Спамер удалён и добавлен в общий чёрный список ({editor_name}, {ts_str})"
                await self._safe_callback_reply(
                    event,
                    chat_id,
                    "Пользователь удалён и добавлен в CAS",
                    format_incident_card(incident, status_line),
                    new_attachments=[self._build_incident_keyboard(incident)],
                    preserve_non_keyboard=True,
                )
            except Exception as exc:
                logger.warning("EDITORIAL_KICK_FAILED incident_id=%s err=%s", incident_id, exc)
                await self._safe_callback_reply(event, chat_id, f"Не удалось удалить: {exc}")
            return

        if action == "uncas":
            removed = self.storage.remove_cas_ban(incident.user_id)
            self.storage.log_action(
                incident.chat_id,
                incident.user_id,
                incident.category,
                incident.matched_rule,
                "снят с Local CAS редактором",
                "editorial_uncas",
            )
            action_logger.info(
                "EDITORIAL_ACTION_UNCAS incident_id=%s chat=%s target_user=%s removed=%s by_editor=%s",
                incident_id,
                incident.chat_id,
                incident.user_id,
                removed,
                editor_id,
            )
            status_line = (
                f"🔓 Автор убран из чёрного списка ({editor_name}, {ts_str})"
                if removed
                else f"ℹ️ Пользователь {incident.user_id} уже отсутствует в Local CAS ({editor_name}, {ts_str})"
            )
            await self._safe_callback_reply(
                event,
                chat_id,
                "Убран из Local CAS" if removed else "Не найден в Local CAS",
                format_incident_card(incident, status_line),
                new_attachments=[self._build_incident_keyboard(incident)],
                preserve_non_keyboard=True,
            )
            return

        if action == "restore":
            try:
                restore_text = incident.text.strip()
                header = f"↩️ Сообщение от {incident.user_name} восстановлено модерацией:"
                full_restore = f"{header}\n\n{restore_text}" if restore_text else header
                restore_atts: list[Any] = []
                for p in incident.media_paths:
                    loaded = await asyncio.to_thread(_read_media_file_sync, p)
                    if loaded is not None:
                        fname, data = loaded
                        restore_atts.append(
                            InputMediaBuffer(buffer=data, filename=fname, type=UploadType.IMAGE)
                        )
                await bot.send_message(
                    chat_id=incident.chat_id,
                    text=full_restore,
                    attachments=restore_atts or None,
                )
                self._record_feedback_and_retrain(incident, label="allow", reviewer_id=editor_id)
                self.storage.remove_latest_strike(incident.chat_id, incident.user_id)
                self.storage.update_incident_status(incident_id, "restored", editor_id)
                self.storage.log_action(
                    incident.chat_id,
                    incident.user_id,
                    incident.category,
                    incident.matched_rule,
                    "возвращено редактором",
                    "editorial_restore",
                )
                action_logger.info(
                    "EDITORIAL_ACTION_RESTORE incident_id=%s chat=%s target_user=%s by_editor=%s",
                    incident_id,
                    incident.chat_id,
                    incident.user_id,
                    editor_id,
                )
                status_line = f"↩️ Сообщение возвращено в чат — бот запомнил ({editor_name}, {ts_str})"
                await self._safe_callback_reply(
                    event,
                    chat_id,
                    "Сообщение возвращено в чат",
                    format_incident_card(incident, status_line),
                    new_attachments=[self._build_incident_keyboard(incident)],
                    preserve_non_keyboard=True,
                )
            except Exception as exc:
                logger.warning("EDITORIAL_RESTORE_FAILED incident_id=%s err=%s", incident_id, exc)
                await self._safe_callback_reply(event, chat_id, f"Ошибка возврата: {exc}")
            return

        if action == "wrong":
            self._record_feedback_and_retrain(incident, label="allow", reviewer_id=editor_id)
            self.storage.remove_latest_strike(incident.chat_id, incident.user_id)
            self.storage.update_incident_status(incident_id, "incorrect", editor_id)
            self.storage.log_action(
                incident.chat_id,
                incident.user_id,
                incident.category,
                incident.matched_rule,
                "помечено как ошибка",
                "feedback_allow",
            )
            action_logger.info(
                "FEEDBACK_WRONG incident_id=%s chat=%s rule=%s by_editor=%s (allow + pHash + ML retrained)",
                incident_id,
                incident.chat_id,
                incident.matched_rule,
                editor_id,
            )
            status_line = f"❌ Помечено как ошибка — бот запомнил, что это не спам ({editor_name}, {ts_str})"
            await self._safe_callback_reply(
                event,
                chat_id,
                "Отмечено: неправильно. Фильтр обучен!",
                format_incident_card(incident, status_line),
                new_attachments=[self._build_incident_keyboard(incident)],
                preserve_non_keyboard=True,
            )
            return

        if action == "right":
            self._record_feedback_and_retrain(incident, label="block", reviewer_id=editor_id)
            self.storage.update_incident_status(incident_id, "correct", editor_id)
            self.storage.log_action(
                incident.chat_id,
                incident.user_id,
                incident.category,
                incident.matched_rule,
                "подтверждено редактором",
                "feedback_block",
            )
            action_logger.info(
                "FEEDBACK_RIGHT incident_id=%s chat=%s rule=%s by_editor=%s (block + pHash + ML retrained)",
                incident_id,
                incident.chat_id,
                incident.matched_rule,
                editor_id,
            )
            status_line = f"✅ Подтверждено как спам — бот запомнил ({editor_name}, {ts_str})"
            await self._safe_callback_reply(
                event,
                chat_id,
                "Отмечено: правильно. Фильтр усилен!",
                format_incident_card(incident, status_line),
                new_attachments=[self._build_incident_keyboard(incident)],
                preserve_non_keyboard=True,
            )
            return

        if action == "exempt":
            self.storage.add_exempt_user(incident.chat_id, incident.user_id)
            self.storage.remove_latest_strike(incident.chat_id, incident.user_id)
            self.storage.log_action(
                incident.chat_id,
                incident.user_id,
                incident.category,
                incident.matched_rule,
                "добавлен в исключения чата",
                "editorial_exempt",
            )
            action_logger.info(
                "EDITORIAL_ACTION_EXEMPT incident_id=%s chat=%s user=%s by_editor=%s",
                incident_id,
                incident.chat_id,
                incident.user_id,
                editor_id,
            )
            status_line = f"🤝 Автор добавлен в «свои» — бот не будет его проверять ({editor_name}, {ts_str})"
            await self._safe_callback_reply(
                event,
                chat_id,
                "Автор добавлен в исключения",
                format_incident_card(incident, status_line),
                new_attachments=[self._build_incident_keyboard(incident)],
                preserve_non_keyboard=True,
            )
            return

        if action == "unexempt":
            self.storage.remove_exempt_user(incident.chat_id, incident.user_id)
            self.storage.log_action(
                incident.chat_id,
                incident.user_id,
                incident.category,
                incident.matched_rule,
                "убран из исключений чата",
                "editorial_unexempt",
            )
            action_logger.info(
                "EDITORIAL_ACTION_UNEXEMPT incident_id=%s chat=%s user=%s by_editor=%s",
                incident_id,
                incident.chat_id,
                incident.user_id,
                editor_id,
            )
            status_line = f"🛡️ Автор снова проверяется ботом ({editor_name}, {ts_str})"
            await self._safe_callback_reply(
                event,
                chat_id,
                "Автор убран из исключений",
                format_incident_card(incident, status_line),
                new_attachments=[self._build_incident_keyboard(incident)],
                preserve_non_keyboard=True,
            )
            return

        if action == "wl":
            wl_domains = self.storage.list_whitelist_domains(incident.chat_id)
            dom = _extract_incident_whitelist_candidate(incident, wl_domains)
            if not dom:
                await self._safe_callback_reply(event, chat_id, "Домен уже в белом списке или не найден.")
                return
            self.storage.add_whitelist_domain(0, dom)
            self.storage.remove_latest_strike(incident.chat_id, incident.user_id)
            self.storage.log_action(
                incident.chat_id,
                incident.user_id,
                incident.category,
                incident.matched_rule,
                f"домен {dom} добавлен в общий белый список",
                "editorial_whitelist",
            )
            action_logger.info(
                "EDITORIAL_ACTION_WHITELIST incident_id=%s chat=%s domain=%s scope=global by_editor=%s",
                incident_id,
                incident.chat_id,
                dom,
                editor_id,
            )
            status_line = f"🌐 Домен {dom} добавлен в общий белый список всех чатов ({editor_name}, {ts_str})"
            await self._safe_callback_reply(
                event,
                chat_id,
                f"Домен {dom} добавлен в белый список",
                format_incident_card(incident, status_line),
                new_attachments=[self._build_incident_keyboard(incident)],
                preserve_non_keyboard=True,
            )
            return

    def _record_feedback_and_retrain(
        self,
        incident: DeletedIncident,
        *,
        label: str,
        reviewer_id: int,
    ) -> None:
        combined_text = " ".join(
            p for p in (incident.text, incident.attachment_texts, incident.ocr_text) if p
        ).strip()
        norm_text = strip_invisible(incident.text).lower()
        self.storage.upsert_feedback_example(
            incident_id=incident.id,
            chat_id=incident.chat_id,
            label=label,
            text=combined_text,
            norm_text=norm_text,
            has_image=bool(incident.media_paths or incident.image_phashes),
            rule=incident.matched_rule,
            reason=incident.reason,
            reviewer_id=reviewer_id,
        )
        if incident.image_phashes:
            self.storage.upsert_image_hashes(incident.id, incident.image_phashes, label)
        self.refresh_feedback_cache()

    async def _safe_callback_reply(
        self,
        event: MessageCallback,
        editorial_chat_id: int | None,
        notice: str,
        new_text: str | None = None,
        *,
        new_attachments: list[Any] | None = None,
        preserve_non_keyboard: bool = False,
    ) -> None:
        if new_text is None:
            try:
                await event.ack(notification=notice)
            except Exception as exc:
                logger.warning("Callback ack error: %r", exc)
            return

        attachments_to_send: list[Any] | None = new_attachments
        had_non_keyboard = False
        if new_attachments is not None and preserve_non_keyboard and event.message and event.message.body:
            orig_atts = event.message.body.attachments or []
            non_kb = [att for att in orig_atts if not isinstance(att, AttachmentButton)]
            if non_kb:
                had_non_keyboard = True
                attachments_to_send = [*non_kb, *new_attachments]

        try:
            await event.answer(
                notification=notice,
                new_text=new_text,
                attachments=attachments_to_send,
            )
            return
        except Exception as exc:
            logger.warning("Callback edit failed (%r), attempting fallback", exc)

        if had_non_keyboard and new_attachments is not None:
            try:
                await event.answer(
                    notification=notice,
                    new_text=new_text,
                    attachments=new_attachments,
                )
                return
            except Exception as retry_exc:
                logger.warning("Callback edit retry without media failed (%r)", retry_exc)

        try:
            await event.ack(notification=notice)
        except Exception as ack_exc:
            logger.warning("Callback fallback ack failed: %r", ack_exc)
        if editorial_chat_id is not None and event.bot is not None:
            try:
                await event.bot.send_message(
                    chat_id=editorial_chat_id,
                    text=new_text,
                    attachments=new_attachments,
                )
            except Exception as msg_exc:
                logger.warning("Callback fallback message failed: %r", msg_exc)


def register_handlers(dp: Dispatcher, controller: ModerationController) -> None:
    """Регистрирует все обработчики событий MAX в диспетчере."""

    @dp.bot_started()
    async def on_bot_started(event: BotStarted) -> None:
        action_logger.info(
            "IGNORED_BOT_STARTED chat_id=%s user_id=%s",
            event.chat_id,
            event.user.user_id if getattr(event, "user", None) else None,
        )

    @dp.bot_added()
    async def on_bot_added(event: BotAdded) -> None:
        controller.admin_cache.invalidate(event.chat_id)
        bot = event.bot
        if bot is None:
            return
        if controller._is_editorial_chat(event.chat_id):
            action_logger.info("BOT_ADDED_EDITORIAL chat_id=%s", event.chat_id)
            kb = InlineKeyboardBuilder()
            kb.row(
                CallbackButton(
                    text="🎛️ Открыть пульт управления",
                    payload="ctrl:open:0",
                    intent=Intent.POSITIVE,
                )
            )
            try:
                welcome_atts: list[Any] = [kb.as_markup()]
                await bot.send_message(
                    chat_id=event.chat_id,
                    text=(
                        "🛡️ Чат редакции подключён!\n"
                        "Управление ботом доступно только отсюда. Справка: /help, Пульт: /panel"
                    ),
                    attachments=welcome_atts,
                )
            except Exception as exc:
                logger.warning("Не удалось отправить приветствие в редакцию %s: %s", event.chat_id, exc)
        else:
            event_chat_type = getattr(event.chat, "type", None) if getattr(event, "chat", None) else None
            if event_chat_type == ChatType.CHANNEL or controller.news_forwarder.is_source_channel(event.chat_id):
                ch_title = getattr(event.chat, "title", None) if getattr(event, "chat", None) else None
                action_logger.info("BOT_ADDED_CHANNEL chat_id=%s title=%r", event.chat_id, ch_title)
            else:
                title = await controller._resolve_chat_title(bot, event.chat_id, event.chat)
                action_logger.info("BOT_ADDED_MODERATED_CHAT chat_id=%s title=%r", event.chat_id, title)

    @dp.bot_removed()
    async def on_bot_removed(event: BotRemoved) -> None:
        controller.storage.remove_known_chat(event.chat_id)
        action_logger.info("BOT_REMOVED chat_id=%s", event.chat_id)

    @dp.user_added()
    async def on_user_added(event: UserAdded) -> None:
        await controller.handle_user_added(event)

    @dp.message_created()
    async def on_message_created(event: MessageCreated) -> None:
        if event.bot is None:
            return
        await controller.process_message(
            event.bot,
            event.message,
            event.timestamp,
            is_edit=False,
            event_chat=event.chat,
        )

    @dp.message_edited()
    async def on_message_edited(event: MessageEdited) -> None:
        if event.bot is None:
            return
        await controller.process_message(
            event.bot,
            event.message,
            event.timestamp,
            is_edit=True,
            event_chat=event.chat,
        )

    @dp.message_removed()
    async def on_message_removed(event: MessageRemoved) -> None:
        controller.news_forwarder.on_channel_message_removed(event.chat_id, event.message_id)

    @dp.message_callback()
    async def on_message_callback(event: MessageCallback) -> None:
        await controller.handle_callback(event)
