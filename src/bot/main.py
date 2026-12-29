"""Точка входа для запуска антиспам-бота MAX, логирования, автоочистки и еженедельной сводки."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from maxapi import Bot, Dispatcher
from maxapi.types import BotCommand

from bot.config import AppConfig
from bot.flood_filter import FloodDetector
from bot.handlers import ModerationController, register_handlers
from bot.llm_classifier import DeepSeekAdClassifier
from bot.news_forwarder import NewsForwarder
from bot.paid_ads import PaidAdManager
from bot.storage import ModerationStorage

logger = logging.getLogger(__name__)
action_logger = logging.getLogger("bot.actions")


def configure_logging(
    log_file: Path,
    log_level: str,
    actions_log_file: Path | None = None,
) -> None:
    """Настраивает логирование в консоль, технический bot.log и журнал действий actions.log."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    resolved_actions = actions_log_file or (log_file.parent / "actions.log")
    resolved_actions.parent.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, log_level, logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    action_fmt = logging.Formatter("%(asctime)s | %(message)s")

    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        h.close()
    root.handlers.clear()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(fmt)

    file_handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(fmt)

    root.addHandler(console_handler)
    root.addHandler(file_handler)

    for h in list(action_logger.handlers):
        h.close()
    action_logger.handlers.clear()
    action_logger.setLevel(logging.INFO)
    action_logger.propagate = True

    actions_handler = RotatingFileHandler(
        filename=str(resolved_actions),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    actions_handler.setLevel(logging.INFO)
    actions_handler.setFormatter(action_fmt)
    action_logger.addHandler(actions_handler)


async def _weekly_report_loop(
    bot: Bot,
    controller: ModerationController,
    interval_hours: int,
) -> None:
    sleep_seconds = max(3600, interval_hours * 3600)
    while True:
        await asyncio.sleep(sleep_seconds)
        await controller.send_quality_report(bot, days=7)


def _should_run_daily_backup(backup_dir: Path, max_age_hours: float = 20.0) -> bool:
    if not backup_dir.is_dir():
        return True
    backups = sorted(
        backup_dir.glob("moderation_*.db"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not backups:
        return True
    age_seconds = time.time() - backups[0].stat().st_mtime
    return age_seconds >= max_age_hours * 3600.0


async def _run_maintenance_cycle(
    storage: ModerationStorage,
    cfg: AppConfig,
    controller: ModerationController,
    *,
    run_prune: bool,
) -> None:
    if run_prune:
        try:
            pruned = await asyncio.to_thread(
                storage.prune_old_data,
                cache_ttl_hours=cfg.llm_cache_ttl_hours,
                media_backup_dir=cfg.media_backup_dir,
            )
            action_logger.info("MAINTENANCE_PRUNE %s", pruned)
        except Exception as exc:
            logger.warning("MAINTENANCE_PRUNE_FAILED err=%s", exc)

    try:
        learned = await asyncio.to_thread(controller.run_auto_learn)
        if learned:
            action_logger.info("MAINTENANCE_AUTO_LEARN count=%s", learned)
    except Exception as exc:
        logger.warning("MAINTENANCE_AUTO_LEARN_FAILED err=%s", exc)

    backup_dir = cfg.database_path.parent / "backups"
    if _should_run_daily_backup(backup_dir):
        try:
            dest = await asyncio.to_thread(
                storage.backup_database,
                backup_dir=backup_dir,
                keep_last=7,
            )
            if dest is not None:
                action_logger.info("MAINTENANCE_BACKUP path=%s", dest)
        except Exception as exc:
            logger.warning("MAINTENANCE_BACKUP_FAILED err=%s", exc)


async def _maintenance_loop(
    storage: ModerationStorage,
    cfg: AppConfig,
    controller: ModerationController,
    interval_seconds: int = 12 * 3600,
) -> None:
    """Периодически очищает кэш/логи, дообучает ML и делает ежедневный бэкап SQLite."""
    await asyncio.sleep(45)
    await _run_maintenance_cycle(storage, cfg, controller, run_prune=False)
    while True:
        await asyncio.sleep(interval_seconds)
        await _run_maintenance_cycle(storage, cfg, controller, run_prune=True)


async def _news_forward_loop(
    bot: Bot,
    news_forwarder: NewsForwarder,
    poll_seconds: int,
) -> None:
    """Периодически отбирает интересные иркутские новости из канала MAX и пересылает в чаты."""
    await asyncio.sleep(12)
    step = max(30, poll_seconds)
    while True:
        try:
            await news_forwarder.run_tick(bot, sync_channel=True)
        except Exception as exc:
            logger.warning("NEWS_LOOP_TICK_FAILED err=%s", exc)
        await asyncio.sleep(step)



async def _paid_ads_loop(
    bot: Bot,
    paid_ad_manager: PaidAdManager,
    storage: ModerationStorage,
    poll_seconds: int = 60,
) -> None:
    """Периодически снимает истекшие закрепы и публикует плановые посты из рекламных пакетов."""
    await asyncio.sleep(20)
    step = max(30, poll_seconds)
    while True:
        try:
            titles = {c.chat_id: c.title for c in storage.list_known_chats()}
            await paid_ad_manager.run_tick(bot, chat_titles=titles)
        except Exception as exc:
            logger.warning("PAID_ADS_LOOP_TICK_FAILED err=%s", exc)
        await asyncio.sleep(step)


async def run_bot(config: AppConfig | None = None) -> None:
    cfg = config or AppConfig.from_env()
    configure_logging(cfg.log_file, cfg.log_level, cfg.actions_log_file)

    storage = ModerationStorage(cfg.database_path, cfg)
    flood_detector = FloodDetector()
    llm_classifier = DeepSeekAdClassifier(cfg, storage=storage)
    news_forwarder = NewsForwarder(cfg, storage)
    paid_ad_manager = PaidAdManager(cfg, storage)
    controller = ModerationController(
        cfg,
        storage,
        flood_detector,
        llm_classifier,
        news_forwarder=news_forwarder,
        paid_ad_manager=paid_ad_manager,
    )

    bot = Bot(token=cfg.token)
    if cfg.api_url:
        bot.set_api_url(cfg.api_url)

    dp = Dispatcher()
    register_handlers(dp, controller)

    report_task: asyncio.Task[None] | None = None
    maint_task: asyncio.Task[None] | None = None
    news_task: asyncio.Task[None] | None = None
    ads_task: asyncio.Task[None] | None = None
    try:
        me = await bot.get_me()
        action_logger.info(
            "BOT_STARTED name=%r username=@%s id=%s editorial_chat_id=%s llm=%s (%s) "
            "news_channel=%s news_targets=%s log=%s actions_log=%s",
            me.first_name,
            me.username,
            me.user_id,
            cfg.editorial_chat_id,
            cfg.openai_model if llm_classifier.is_configured else "disabled",
            cfg.default_llm_mode,
            cfg.news_source_channel_id,
            list(cfg.news_target_chat_ids),
            cfg.log_file,
            cfg.actions_log_file,
        )

        try:
            await bot.set_commands(
                BotCommand(name="panel", description="Кнопочный пульт управления ботом"),
                BotCommand(name="news", description="Автопересылка иркутских новостей из канала"),
                BotCommand(name="ads", description="Оплаченная реклама: размещение, закрепы и выручка"),
                BotCommand(name="help", description="Справка по управлению из редакции"),
                BotCommand(name="chats", description="Список модерируемых чатов"),
                BotCommand(name="status", description="Настройки и статистика"),
                BotCommand(name="metrics", description="Метрики точности, кэша и токенов LLM"),
                BotCommand(name="mod", description="Вкл/выкл модерацию: /mod on|off"),
                BotCommand(name="llm", description="Режим DeepSeek: smart|all|off"),
                BotCommand(name="ml", description="Локальный ML-фильтр: on|off"),
                BotCommand(name="ocr", description="OCR и QR на фото: on|off"),
                BotCommand(name="private", description="Частные объявления: /private on|off"),
                BotCommand(name="links", description="Блокировка ссылок: /links on|off"),
                BotCommand(name="marketplaces", description="Ссылки Ozon/WB: /marketplaces on|off"),
                BotCommand(name="allow_ad", description="Разрешить рекламу автора: <user_id> [дней]"),
                BotCommand(name="allow_post", description="Разрешить пост/фразу: [дней] <фраза>"),
                BotCommand(name="sandbox", description="Песочница новичков: <часов> <сообщ>"),
                BotCommand(name="crosschat", description="Кросс-чат фильтр: <чатов> <сек>"),
                BotCommand(name="raid", description="Режим анти-рейда: on|off"),
                BotCommand(name="cas", description="Межчатовый бан-лист: add|del|list"),
                BotCommand(name="banword", description="Стоп-слова: add|del|list <фраза>"),
                BotCommand(name="whitelist", description="Белый список доменов: add|del|list"),
                BotCommand(name="learn_stats", description="Статистика обучения фильтра"),
                BotCommand(name="logs", description="Последние 10 удалений"),
            )
        except Exception as exc:
            logger.warning("Не удалось зарегистрировать команды бота: %s", exc)

        if cfg.weekly_report_enabled and cfg.editorial_chat_id is not None:
            report_task = asyncio.create_task(
                _weekly_report_loop(bot, controller, cfg.weekly_report_interval_hours)
            )
        maint_task = asyncio.create_task(_maintenance_loop(storage, cfg, controller))
        if news_forwarder.is_configured:
            news_task = asyncio.create_task(
                _news_forward_loop(bot, news_forwarder, cfg.news_poll_seconds)
            )

        ads_task = asyncio.create_task(_paid_ads_loop(bot, paid_ad_manager, storage))
        await bot.delete_webhook()
        await dp.start_polling(bot)
    finally:
        action_logger.info("BOT_STOPPED освобождение ресурсов")
        for bg_task in (report_task, maint_task, news_task, ads_task):
            if bg_task is not None:
                bg_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await bg_task
        await news_forwarder.close()
        await controller.url_checker.close()
        await llm_classifier.close()
        storage.close()
        await bot.close_session()


def main() -> None:
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        logger.info("Бот остановлен пользователем.")


if __name__ == "__main__":
    main()
