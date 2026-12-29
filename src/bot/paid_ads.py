"""Оплаченная реклама: тарифы, автопубликация пакетов, автозакреп/автооткреп и учёт выручки."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from maxapi import Bot
from maxapi.enums.upload_type import UploadType
from maxapi.types import InputMediaBuffer

from bot.config import AppConfig
from bot.storage import ModerationStorage, PaidAdCampaign

logger = logging.getLogger(__name__)
action_logger = logging.getLogger("bot.actions")


@dataclass(frozen=True, slots=True)
class PaidAdTariff:
    """Описание тарифа на оплаченную рекламу."""

    code: str
    title: str
    short_title: str
    price_rub: int
    total_posts: int
    pin_hours: int
    pin_count: int
    duration_days: int


PAID_AD_TARIFFS: dict[str, PaidAdTariff] = {
    "single": PaidAdTariff(
        code="single",
        title="Обычный пост",
        short_title="📝 Обычный пост — 600 ₽",
        price_rub=600,
        total_posts=1,
        pin_hours=0,
        pin_count=0,
        duration_days=1,
    ),
    "pin24": PaidAdTariff(
        code="pin24",
        title="Закреп 24 часа",
        short_title="📌 Закреп 24 ч — 1000 ₽",
        price_rub=1000,
        total_posts=1,
        pin_hours=24,
        pin_count=1,
        duration_days=1,
    ),
    "pin48": PaidAdTariff(
        code="pin48",
        title="Закреп 48 часов",
        short_title="📌 Закреп 48 ч — 1500 ₽",
        price_rub=1500,
        total_posts=1,
        pin_hours=48,
        pin_count=1,
        duration_days=2,
    ),
    "pack12": PaidAdTariff(
        code="pack12",
        title="Месячный пакет (12 постов)",
        short_title="📦 Пакет 12 постов — 4000 ₽",
        price_rub=4000,
        total_posts=12,
        pin_hours=0,
        pin_count=0,
        duration_days=30,
    ),
    "pack12_pin2": PaidAdTariff(
        code="pack12_pin2",
        title="Месячный пакет + 2 закрепа",
        short_title="🔥 Пакет + 2 закрепа — 5000 ₽",
        price_rub=5000,
        total_posts=12,
        pin_hours=24,
        pin_count=2,
        duration_days=30,
    ),
}

TARIFF_ORDER: tuple[str, ...] = ("single", "pin24", "pin48", "pack12", "pack12_pin2")


def _format_rub(amount: int) -> str:
    return f"{int(amount):,}".replace(",", " ") + " ₽"


def _read_media_file(path_str: str) -> tuple[str, bytes] | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        return p.name, p.read_bytes()
    except OSError:
        return None


def compute_next_publish_time(
    base_ts: float,
    interval_hours: float = 60.0,
    day_start_hour: int = 10,
    day_end_hour: int = 20,
) -> float:
    """Вычисляет время следующей публикации пакета строго в дневное окно (10:00–20:00)."""
    dt = datetime.fromtimestamp(base_ts + interval_hours * 3600.0)
    if dt.hour < day_start_hour:
        dt = dt.replace(hour=day_start_hour, minute=0, second=0, microsecond=0)
    elif dt.hour >= day_end_hour:
        dt = (dt + timedelta(days=1)).replace(hour=day_start_hour, minute=0, second=0, microsecond=0)
    return dt.timestamp()


def should_pin_post(campaign: PaidAdCampaign, next_post_index: int) -> bool:
    """Определяет, нужно ли закреплять текущий (1-based) пост кампании."""
    if campaign.pin_hours <= 0 or campaign.pin_count <= 0 or campaign.pins_used >= campaign.pin_count:
        return False
    if campaign.pin_count == 1:
        return next_post_index == 1
    midpoint = max(2, campaign.total_posts // 2 + 1)
    return next_post_index in (1, midpoint)


class PaidAdManager:
    """Менеджер платных размещений: публикация, автозакреп/автооткреп, пакеты и отчёт по выручке."""

    def __init__(self, config: AppConfig, storage: ModerationStorage) -> None:
        self.config = config
        self.storage = storage
        self.media_dir = config.database_path.parent / "paid_ads_media"
        self.media_dir.mkdir(parents=True, exist_ok=True)

    async def publish_campaign_post(
        self,
        bot: Bot,
        campaign: PaidAdCampaign,
        *,
        chat_titles: dict[int, str] | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Публикует очередной пост кампании в выбранные чаты, при необходимости закрепляет."""
        now = now_ts if now_ts is not None else time.time()
        post_idx = campaign.posts_sent + 1
        do_pin = should_pin_post(campaign, post_idx)
        titles = chat_titles or {}

        attachments: list[Any] = []
        for path_str in campaign.media_paths:
            loaded = await asyncio.to_thread(_read_media_file, path_str)
            if loaded is not None:
                fname, data = loaded
                attachments.append(
                    InputMediaBuffer(buffer=data, filename=fname, type=UploadType.IMAGE)
                )

        sent_chats: list[int] = []
        failed_chats: list[tuple[int, str]] = []
        pinned_chats: list[int] = []
        unpin_at: float | None = (now + campaign.pin_hours * 3600.0) if do_pin else None

        for cid in campaign.target_chat_ids:
            try:
                sent = await bot.send_message(
                    chat_id=cid,
                    text=campaign.text or None,
                    attachments=attachments or None,
                )
                sent_chats.append(cid)
                mid = getattr(getattr(getattr(sent, "message", None), "body", None), "mid", None)
                if do_pin and mid and unpin_at is not None:
                    try:
                        await bot.pin_message(chat_id=cid, message_id=str(mid), notify=True)
                        self.storage.create_paid_ad_pin(
                            campaign.id, cid, str(mid), now, unpin_at
                        )
                        pinned_chats.append(cid)
                    except Exception as pin_exc:
                        logger.warning(
                            "PAID_AD_PIN_FAILED campaign_id=%s chat=%s err=%s",
                            campaign.id,
                            cid,
                            pin_exc,
                        )
            except Exception as exc:
                label = titles.get(cid, str(cid))
                failed_chats.append((cid, str(exc)))
                logger.warning(
                    "PAID_AD_SEND_FAILED campaign_id=%s chat=%s (%s) err=%s",
                    campaign.id,
                    cid,
                    label,
                    exc,
                )

        if not sent_chats:
            retry_at = now + 1800.0
            self.storage.mark_paid_ad_post_sent(
                campaign.id,
                posts_sent=campaign.posts_sent,
                pins_used=campaign.pins_used,
                next_publish_at=retry_at,
                completed=False,
            )
            action_logger.warning(
                "PAID_AD_ALL_CHATS_FAILED campaign_id=%s tariff=%s failed=%s retry_at=%s",
                campaign.id,
                campaign.tariff_code,
                len(failed_chats),
                int(retry_at),
            )
            return {
                "sent_chats": sent_chats,
                "failed_chats": failed_chats,
                "pinned_chats": pinned_chats,
                "post_idx": campaign.posts_sent,
                "total_posts": campaign.total_posts,
                "completed": False,
                "next_publish_at": retry_at,
                "unpin_at": None,
            }

        completed = post_idx >= campaign.total_posts
        next_publish_at = None if completed else compute_next_publish_time(now)
        new_pins_used = campaign.pins_used + (1 if pinned_chats else 0)
        self.storage.mark_paid_ad_post_sent(
            campaign.id,
            posts_sent=post_idx,
            pins_used=new_pins_used,
            next_publish_at=next_publish_at,
            completed=completed,
        )
        action_logger.info(
            "PAID_AD_PUBLISHED campaign_id=%s tariff=%s post=%s/%s sent=%s pinned=%s failed=%s completed=%s",
            campaign.id,
            campaign.tariff_code,
            post_idx,
            campaign.total_posts,
            sent_chats,
            pinned_chats,
            len(failed_chats),
            completed,
        )
        return {
            "sent_chats": sent_chats,
            "failed_chats": failed_chats,
            "pinned_chats": pinned_chats,
            "post_idx": post_idx,
            "total_posts": campaign.total_posts,
            "completed": completed,
            "next_publish_at": next_publish_at,
            "unpin_at": unpin_at if pinned_chats else None,
        }

    async def process_due_pins(
        self,
        bot: Bot,
        *,
        chat_titles: dict[int, str] | None = None,
        now_ts: float | None = None,
    ) -> int:
        """Снимает истекшие рекламные закрепы (не трогая более новые чужие закрепы)."""
        now = now_ts if now_ts is not None else time.time()
        titles = chat_titles or {}
        due_pins = self.storage.list_due_paid_ad_pins(now)
        processed = 0
        for pin in due_pins:
            try:
                should_unpin = True
                try:
                    current = await bot.get_pin_message(pin.chat_id)
                    cur_mid = getattr(
                        getattr(getattr(current, "message", None), "body", None),
                        "mid",
                        None,
                    )
                    if cur_mid is not None and str(cur_mid) != pin.message_id:
                        should_unpin = False
                except Exception as check_exc:
                    logger.debug(
                        "PAID_AD_GET_PIN_CHECK_FAILED chat=%s err=%s",
                        pin.chat_id,
                        check_exc,
                    )
                if should_unpin:
                    await bot.delete_pin_message(pin.chat_id)
                self.storage.mark_paid_ad_pin_done(pin.id, status="unpinned", unpinned_at=now)
                processed += 1
                chat_lbl = titles.get(pin.chat_id, f"чат {pin.chat_id}")
                action_logger.info(
                    "PAID_AD_UNPINNED campaign_id=%s pin_id=%s chat=%s unpinned=%s",
                    pin.campaign_id,
                    pin.id,
                    pin.chat_id,
                    should_unpin,
                )
                if self.config.editorial_chat_id is not None and should_unpin:
                    with contextlib.suppress(Exception):
                        await bot.send_message(
                            chat_id=self.config.editorial_chat_id,
                            text=f"📌 Закреп по рекламе #{pin.campaign_id} в чате «{chat_lbl}» снят по сроку.",
                        )
            except Exception as exc:
                logger.warning(
                    "PAID_AD_UNPIN_FAILED pin_id=%s chat=%s err=%s",
                    pin.id,
                    pin.chat_id,
                    exc,
                )
        return processed

    async def run_tick(
        self,
        bot: Bot,
        *,
        chat_titles: dict[int, str] | None = None,
    ) -> dict[str, int]:
        """Фоновый цикл: снимает истекшие закрепы и публикует плановые посты из пакетов."""
        now = time.time()
        titles = chat_titles or {}
        unpinned = await self.process_due_pins(bot, chat_titles=titles, now_ts=now)
        due_campaigns = self.storage.list_due_paid_ad_campaigns(now)
        published = 0
        for camp in due_campaigns:
            res = await self.publish_campaign_post(
                bot, camp, chat_titles=titles, now_ts=now
            )
            published += 1
            if self.config.editorial_chat_id is not None:
                sent_names = ", ".join(titles.get(c, str(c)) for c in res["sent_chats"]) or "ни в один"
                lines = [
                    f"📢 Автовыход рекламы #{camp.id} ({camp.tariff_title})",
                    f"• Пост {res['post_idx']} из {res['total_posts']} · чаты: {sent_names}",
                ]
                if res["pinned_chats"]:
                    unpin_str = (
                        datetime.fromtimestamp(res["unpin_at"]).strftime("%d.%m %H:%M")
                        if res["unpin_at"]
                        else ""
                    )
                    lines.append(f"• Закреплён до {unpin_str}")
                if res["completed"]:
                    lines.append("• Пакет полностью выполнен ✅")
                elif res["next_publish_at"]:
                    next_str = datetime.fromtimestamp(res["next_publish_at"]).strftime("%d.%m %H:%M")
                    lines.append(f"• Следующий выход: {next_str}")
                with contextlib.suppress(Exception):
                    await bot.send_message(
                        chat_id=self.config.editorial_chat_id,
                        text="\n".join(lines),
                    )
        return {"unpinned": unpinned, "published": published}

    def format_ads_dashboard(
        self,
        *,
        chat_titles: dict[int, str] | None = None,
        days: int = 30,
    ) -> str:
        """Форматирует понятную сводку по оплаченной рекламе, активным пакетам и выручке."""
        summary = self.storage.get_paid_ads_summary(days=days)
        titles = chat_titles or {}
        lines = [
            "📢 Оплаченная реклама",
            f"💰 Выручка за {summary['days']} дн.: {summary['campaigns_count']} размещ. на {_format_rub(summary['revenue_rub'])}",
        ]

        active_campaigns: list[PaidAdCampaign] = summary["active_campaigns"]
        if active_campaigns:
            lines.append("")
            lines.append("Активные пакеты:")
            for c in active_campaigns[:8]:
                next_txt = (
                    datetime.fromtimestamp(c.next_publish_at).strftime("%d.%m %H:%M")
                    if c.next_publish_at
                    else "—"
                )
                snippet = " ".join(c.text.split())[:35] or "(без текста)"
                lines.append(
                    f"• #{c.id} · {c.tariff_title} · {c.posts_sent}/{c.total_posts} · след. {next_txt} · «{snippet}»"
                )
        else:
            lines.append("")
            lines.append("Активных пакетов сейчас нет.")

        active_pins = summary["active_pins"]
        if active_pins:
            lines.append("")
            lines.append("Сейчас в закрепе:")
            for pin in active_pins[:6]:
                c_title = titles.get(pin.chat_id, f"чат {pin.chat_id}")
                unpin_txt = datetime.fromtimestamp(pin.unpin_at).strftime("%d.%m %H:%M")
                lines.append(f"• #{pin.campaign_id} · {c_title} — открепится {unpin_txt}")

        lines.append("")
        lines.append("Тарифы:")
        lines.append("• Обычный пост — 600 ₽")
        lines.append("• Закреп 24 ч — 1 000 ₽ · 48 ч — 1 500 ₽")
        lines.append("• Месячный пакет (12 постов) — 4 000 ₽")
        lines.append("• Месячный пакет + 2 закрепа — 5 000 ₽")
        return "\n".join(lines)
