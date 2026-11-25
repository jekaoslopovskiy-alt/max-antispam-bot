"""Точка входа для запуска антиспам-бота MAX, логирования, автоочистки и еженедельной сводки."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from maxapi import Bot, Dispatcher
from maxapi.types import BotCommand

from bot.config import AppConfig
from bot.flood_filter import FloodDetector
from bot.handlers import ModerationController, register_handlers
from bot.llm_classifier import DeepSeekAdClassifier
from bot.storage import ModerationStorage

logger = logging.getLogger(__name__)


def configure_logging(log_file: Path, log_level: str) -> None:
    """Настраивает логирование всех действий бота в консоль и в ротируемый файл."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, log_level, logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    root = logging.getLogger()
    root.setLevel(level)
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


async def _weekly_report_loop(
    bot: Bot,
    controller: ModerationController,
    interval_hours: int,
) -> None:
    sleep_seconds = max(3600, interval_hours * 3600)
    while True:
        await asyncio.sleep(sleep_seconds)
        await controller.send_quality_report(bot, days=7)


async def _maintenance_loop(
    storage: ModerationStorage,
    cfg: AppConfig,
    interval_seconds: int = 12 * 3600,
) -> None:
    """Периодически очищает устаревший кэш LLM, старые логи и резервные медиафайлы."""
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            pruned = await asyncio.to_thread(
                storage.prune_old_data,
                cache_ttl_hours=cfg.llm_cache_ttl_hours,
                media_backup_dir=cfg.media_backup_dir,
            )
            logger.info("MAINTENANCE_PRUNE %s", pruned)
        except Exception as exc:
            logger.warning("MAINTENANCE_PRUNE_FAILED err=%s", exc)


async def run_bot(config: AppConfig | None = None) -> None:
    cfg = config or AppConfig.from_env()
    configure_logging(cfg.log_file, cfg.log_level)

    storage = ModerationStorage(cfg.database_path, cfg)
    flood_detector = FloodDetector()
    llm_classifier = DeepSeekAdClassifier(cfg, storage=storage)
    controller = ModerationController(cfg, storage, flood_detector, llm_classifier)

    bot = Bot(token=cfg.token)
    if cfg.api_url:
        bot.set_api_url(cfg.api_url)

    dp = Dispatcher()
    register_handlers(dp, controller)

    report_task: asyncio.Task[None] | None = None
    maint_task: asyncio.Task[None] | None = None
    try:
        me = await bot.get_me()
        logger.info(
            "Запуск бота: %s (@%s, id=%s), editorial_chat_id=%s, LLM=%s (%s), log_file=%s",
            me.first_name,
            me.username,
            me.user_id,
            cfg.editorial_chat_id,
            cfg.openai_model if llm_classifier.is_configured else "disabled",
            cfg.default_llm_mode,
            cfg.log_file,
        )

        try:
            await bot.set_commands(
                BotCommand(name="panel", description="Кнопочный пульт управления ботом"),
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
        maint_task = asyncio.create_task(_maintenance_loop(storage, cfg))

        await bot.delete_webhook()
        await dp.start_polling(bot)
    finally:
        logger.info("Остановка бота и освобождение ресурсов.")
        for bg_task in (report_task, maint_task):
            if bg_task is not None:
                bg_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await bg_task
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
