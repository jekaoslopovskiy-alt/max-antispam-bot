"""ML/LLM-классификатор рекламы (DeepSeek): кэш, orjson, ресайз фото, семафор и circuit breaker."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from io import BytesIO
from typing import TYPE_CHECKING, Any

import aiohttp
from PIL import Image

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None  # type: ignore[assignment]

from bot.ad_filter import MessageSnapshot, ModerationDecision, strip_invisible
from bot.config import AppConfig, ChatPolicy

if TYPE_CHECKING:
    from bot.storage import FeedbackExample, ModerationStorage

logger = logging.getLogger(__name__)

_MAX_IMAGES_PER_MESSAGE = 3
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_VISION_SIDE = 1280
_DOWNSCALE_BYTES_THRESHOLD = 512 * 1024
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

ImageFetcher = Callable[[str], Awaitable[bytes | None]]


def _json_dumps(obj: Any) -> str:
    if orjson is not None:
        return orjson.dumps(obj).decode("utf-8")
    return json.dumps(obj, ensure_ascii=False)


def _json_loads(raw: str) -> Any:
    if orjson is not None:
        return orjson.loads(raw)
    return json.loads(raw)


def detect_image_mime(data: bytes) -> str:
    """Определяет MIME-тип изображения по сигнатуре байтов."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def downscale_image_if_needed(raw: bytes, max_side: int = _MAX_VISION_SIDE) -> bytes:
    """Сжимает крупные фото перед отправкой в Vision API; возвращает оригинал при ошибке декодирования."""
    if not raw:
        return raw
    try:
        with Image.open(BytesIO(raw)) as img:
            w, h = img.size
            if max(w, h) <= max_side and len(raw) <= _DOWNSCALE_BYTES_THRESHOLD:
                return raw
            rgb = img.convert("RGB")
            if max(w, h) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            out = BytesIO()
            rgb.save(out, format="JPEG", quality=82, optimize=True)
            compressed = out.getvalue()
            return compressed if len(compressed) < len(raw) or max(w, h) > max_side else raw
    except Exception:
        return raw


def _build_system_prompt(
    allow_private_ads: bool,
    feedback_examples: Sequence[FeedbackExample] = (),
) -> str:
    private_rule = (
        "2. ЧАСТНЫЕ ОБЪЯВЛЕНИЯ ОТ ФИЗИЧЕСКИХ ЛИЦ — РАЗРЕШЕНЫ (is_violation=false, ad_type=\"private\"):\n"
        "   - Частник продаёт/покупает/отдаёт свою личную вещь, автомобиль, свои б/у шины, запчасти из гаража и т.п.\n"
        "   - Обычное фото своей машины, детали, поломки, дороги, мема или личного товара без рекламного макета и брендинга.\n"
        "3. КОММЕРЧЕСКАЯ РЕКЛАМА И СПАМ — ЗАПРЕЩЕНЫ (is_violation=true, ad_type=\"commercial\" или \"spam\"):\n"
        "   - Автосалоны, магазины запчастей/шин, СТО, автосервисы, шиномонтажи, детейлинг, автоподбор, выкуп авто как бизнес, эвакуатор-сервис.\n"
        "   - Кредитные/страховые агенты, оптовые/постоянные продажи, прайс-листы, акции, скидки по промокоду, доставка по РФ.\n"
        "   - Реклама каналов, групп, ботов, заработка, ставок, казино, криптовалют.\n"
        "   - КАРТИНКИ БЕЗ ТЕКСТА или с минимумом текста: рекламные баннеры, флаеры, визитки, прайс-листы, афиши акций/скидок, "
        "скриншоты рекламных объявлений/каналов, промо-картинки с QR-кодом или призывом купить/подписаться/позвонить в сервис."
        if allow_private_ads
        else "2. ЛЮБАЯ РЕКЛАМА (И КОММЕРЧЕСКАЯ, И ЧАСТНЫЕ ОБЪЯВЛЕНИЯ) — ЗАПРЕЩЕНА (is_violation=true).\n"
        "   Разрешено только обычное общение участников, вопросы по ремонту/дорогам, обсуждения и личные не-рекламные фото."
    )

    marketplace_rule = (
        "\n4. ССЫЛКИ НА МАРКЕТПЛЕЙСЫ (Ozon, Wildberries / WB) И РЕКОМЕНДАЦИИ ТОВАРОВ:\n"
        "   - РАЗРЕШЕНО (is_violation=false, ad_type=\"none\"): участник рекомендует товар в ответ на вопрос/просьбу "
        "другого участника или в ходе обсуждения, делится личным опытом покупки («сам брал такой», «вот норм вариант», "
        "«держи ссылку/артикул»), без признаков продвижения своего магазина или партнёрки. "
        "Учитывай, что авто-превью ссылки маркетплейса часто содержит шаблонные слова («скидки», «бесплатная доставка», "
        "«в интернет-магазине») — оценивай именно текст/намерение самого участника и контекст беседы.\n"
        "   - ЗАПРЕЩЕНО (is_violation=true, ad_type=\"commercial\"): продавец/производитель/менеджер продвигает СВОЙ товар, "
        "свой магазин, бренд, карточку продавца (`/seller/`, `erid=`), скидки/промокоды от магазина или делает "
        "неспрошенный рекламный вброс товара (когда в контексте/ответе никто не просил рекомендацию и текст звучит как реклама)."
    )

    calibration_block = ""
    if feedback_examples:
        lines = ["\n\nПОХОЖИЕ ПРИМЕРЫ ОТ РЕДАКЦИИ СООБЩЕСТВА (учитывай при решении):"]
        for ex in feedback_examples[:12]:
            snippet = strip_invisible(ex.text)[:180].replace("\n", " ")
            if not snippet:
                continue
            verdict_txt = "РАЗРЕШЕНО (не удалять)" if ex.label == "allow" else "ЗАПРЕЩЕНО (реклама)"
            lines.append(f"- [{verdict_txt}] «{snippet}»")
        if len(lines) > 1:
            calibration_block = "\n".join(lines)

    return (
        "Ты модератор автомобильного чата в мессенджере MAX. Твоя задача — отличить обычное общение "
        "и допустимые сообщения от запрещённой рекламы.\n\n"
        "ПРАВИЛА:\n"
        "1. Обычное общение, вопросы, советы, обсуждение авто/дорог, шутки — РАЗРЕШЕНЫ (is_violation=false, ad_type=\"none\").\n"
        f"{private_rule}"
        f"{marketplace_rule}"
        f"{calibration_block}\n\n"
        "\n5. ПЕРЕСЛАННЫЕ НОВОСТИ, РОЛИКИ И МЕМЫ С ПОДПИСЬЮ КАНАЛА:\n"
        "   - РАЗРЕШЕНО (is_violation=false, ad_type=\"none\"): участник переслал новость (например, ДТП или дорожную ситуацию), "
        "полезный ролик или мем, к которому автоматически приклеена стандартная подпись/хвост канала "
        "(«Сообщество инженеров» и т.п.), без коммерческого предложения.\n"
        "   - ЗАПРЕЩЕНО (is_violation=true, ad_type=\"spam\"): прямая реклама стороннего канала с призывом подписаться ради скидок, "
        "рецептов, ставок, заработка, услуг, промокодов или явно оффтоп-продвижение канала.\n"
        "   - ИСКЛЮЧЕНИЕ — ЗАПРЕЩЕНО (is_violation=true, ad_type=\"spam\"): любые посты, пересылки, ссылки или подписи "
        "канала «ДТП 38» / дтп38 / dtp38 блокируются всегда, даже если это новость о ДТП.\n\n"
        "Отвечай СТРОГО одним JSON-объектом без markdown-обёртки:\n"
        '{"is_violation": true/false, "ad_type": "commercial"|"private"|"spam"|"none", '
        '"reason": "краткое пояснение на русском до 12 слов", "confidence": 0.0..1.0}'
    )


def parse_llm_verdict(raw_content: str) -> dict[str, Any] | None:
    """Надёжно извлекает JSON-вердикт из ответа модели."""
    text = (raw_content or "").strip()
    if not text:
        return None
    try:
        parsed = _json_loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception as exc:
        logger.debug("Direct JSON parse fallback: %s", exc)

    match = _JSON_OBJECT_RE.search(text)
    if not match:
        return None
    try:
        parsed = _json_loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


class DeepSeekAdClassifier:
    """Асинхронный клиент DeepSeek с кэшем, ресайзом фото, семафором и circuit breaker."""

    def __init__(
        self,
        config: AppConfig,
        storage: ModerationStorage | None = None,
        *,
        max_concurrency: int = 5,
        failure_threshold: int = 5,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self._api_key = config.openai_api_key
        self._base_url = config.openai_base_url.rstrip("/")
        self._model = config.openai_model
        self._reasoning_effort = (config.llm_reasoning_effort or "").strip()
        self._cache_ttl_hours = config.llm_cache_ttl_hours
        self._timeout = aiohttp.ClientTimeout(total=max(3.0, config.llm_timeout_seconds))
        self._storage = storage
        self._session: aiohttp.ClientSession | None = None
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(5.0, cooldown_seconds)
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    @property
    def is_circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_open_until

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._failure_threshold:
            self._circuit_open_until = time.monotonic() + self._cooldown_seconds
            logger.warning(
                "LLM_CIRCUIT_OPEN failures=%s cooldown=%ss",
                self._consecutive_failures,
                self._cooldown_seconds,
            )

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=20, ttl_dns_cache=300)
            self._session = aiohttp.ClientSession(timeout=self._timeout, connector=connector)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    def _build_cache_key(
        self,
        *,
        cleaned_text: str,
        extra_text: str,
        ocr_text: str,
        qr_texts: Sequence[str],
        image_phashes: Sequence[str],
        image_urls: Sequence[str],
        reply_to_text: str = "",
        reply_to_other_user: bool = False,
        recent_chat_context: Sequence[str] = (),
        in_sandbox: bool = False,
        is_forward: bool = False,
        allow_private_ads: bool,
        feedback_version: int,
    ) -> str | None:
        if image_urls and not image_phashes:
            return None
        key_obj = {
            "model": self._model,
            "reasoning_effort": self._reasoning_effort,
            "t": cleaned_text.lower(),
            "e": extra_text.lower(),
            "o": ocr_text.lower(),
            "q": list(qr_texts),
            "p": sorted(image_phashes),
            "r": reply_to_text.lower(),
            "ro": reply_to_other_user,
            "ctx": [c.lower() for c in recent_chat_context],
            "sb": in_sandbox,
            "fwd": is_forward,
            "priv": allow_private_ads,
            "fv": feedback_version,
        }
        return hashlib.sha256(_json_dumps(key_obj).encode("utf-8")).hexdigest()

    def _verdict_to_decision(
        self,
        verdict: dict[str, Any],
        policy: ChatPolicy,
        *,
        has_images: bool,
    ) -> ModerationDecision:
        is_violation = bool(verdict.get("is_violation", False))
        ad_type = str(verdict.get("ad_type", "none")).lower()
        try:
            confidence = float(verdict.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        reason = str(verdict.get("reason") or "коммерческая реклама").strip()

        if policy.allow_private_ads and ad_type == "private":
            return ModerationDecision(is_violation=False)

        if is_violation and confidence >= policy.llm_confidence:
            rule_name = "llm_vision_ad" if has_images else "llm_text_ad"
            return ModerationDecision(
                is_violation=True,
                category="ad",
                reason=reason,
                matched_rule=rule_name,
                score=int(round(confidence * 10)),
            )

        return ModerationDecision(is_violation=False)

    async def classify(
        self,
        snapshot: MessageSnapshot,
        policy: ChatPolicy,
        *,
        image_fetcher: ImageFetcher | None = None,
        feedback_examples: Sequence[FeedbackExample] = (),
        image_phashes: Sequence[str] = (),
        ocr_text: str = "",
        qr_texts: Sequence[str] = (),
        recent_chat_context: Sequence[str] = (),
        in_sandbox: bool = False,
        extra_urls: Sequence[str] = (),
        feedback_version: int = 0,
    ) -> ModerationDecision:
        """Классифицирует текст и/или изображения сообщения через DeepSeek."""
        if not self.is_configured:
            return ModerationDecision(is_violation=False)

        cleaned_text = strip_invisible(snapshot.text)
        extra_text = strip_invisible(" | ".join(t for t in snapshot.attachment_texts if t))
        cleaned_ocr = strip_invisible(ocr_text)
        cleaned_reply = strip_invisible(snapshot.reply_to_text)[:240]
        cleaned_ctx = [strip_invisible(c)[:200] for c in recent_chat_context if strip_invisible(c)]
        has_images = bool(snapshot.image_urls)

        # 1. Проверка кэша LLM
        cache_key = self._build_cache_key(
            cleaned_text=cleaned_text,
            extra_text=extra_text,
            ocr_text=cleaned_ocr,
            qr_texts=qr_texts,
            image_phashes=image_phashes,
            image_urls=snapshot.image_urls,
            reply_to_text=cleaned_reply,
            reply_to_other_user=snapshot.reply_to_other_user,
            recent_chat_context=cleaned_ctx,
            in_sandbox=in_sandbox,
            is_forward=snapshot.is_forward,
            allow_private_ads=policy.allow_private_ads,
            feedback_version=feedback_version,
        )
        if cache_key and self._storage is not None:
            cached_verdict = self._storage.get_llm_cache(cache_key, self._cache_ttl_hours)
            if cached_verdict is not None:
                decision = self._verdict_to_decision(cached_verdict, policy, has_images=has_images)
                self._storage.record_llm_metric(
                    chat_id=snapshot.chat_id,
                    model=self._model,
                    cache_hit=True,
                    latency_ms=0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    is_violation=decision.is_violation,
                    has_image=has_images,
                )
                return decision

        # 2. Проверка Circuit Breaker (если API временно недоступен — мгновенный пропуск)
        if self.is_circuit_open:
            return ModerationDecision(is_violation=False)

        summary_lines: list[str] = []
        if snapshot.is_forward:
            summary_lines.append("[Сообщение переслано из другого чата/канала]")
        if in_sandbox:
            summary_lines.append("[Автор — новый участник чата (в песочнице)]")
        if cleaned_reply:
            reply_label = (
                "Ответ на сообщение другого участника"
                if snapshot.reply_to_other_user
                else "Ответ на предыдущее сообщение"
            )
            summary_lines.append(f"{reply_label}:\n«{cleaned_reply}»")
        if cleaned_ctx:
            ctx_lines = "\n".join(f"- «{c}»" for c in cleaned_ctx[:4])
            summary_lines.append(f"Недавние сообщения других участников в чате:\n{ctx_lines}")
        if cleaned_text:
            summary_lines.append(f"Текст сообщения:\n{cleaned_text}")
        else:
            summary_lines.append("Текст сообщения отсутствует (только вложения/фото).")
        if extra_text:
            summary_lines.append(f"Текст вложения/превью:\n{extra_text}")
        if cleaned_ocr:
            summary_lines.append(f"Распознанный OCR-текст на фото:\n{cleaned_ocr}")
        if qr_texts:
            summary_lines.append("QR-коды на фото: " + ", ".join(qr_texts[:5]))
        all_shown_urls = list(dict.fromkeys([*snapshot.markup_urls, *extra_urls]))
        if all_shown_urls:
            summary_lines.append("Ссылки: " + ", ".join(all_shown_urls[:5]))

        content_parts: list[dict[str, Any]] = [{"type": "text", "text": "\n\n".join(summary_lines)}]

        attached_images = 0
        for img_url in snapshot.image_urls[:_MAX_IMAGES_PER_MESSAGE]:
            data_url = await self._prepare_image_url(img_url, image_fetcher)
            if data_url:
                content_parts.append({"type": "image_url", "image_url": {"url": data_url}})
                attached_images += 1

        if not cleaned_text and not extra_text and not cleaned_ocr and not qr_texts and attached_images == 0:
            return ModerationDecision(is_violation=False)

        payload = {
            "model": self._model,
            "temperature": 0.0,
            "max_tokens": 220,
            "messages": [
                {
                    "role": "system",
                    "content": _build_system_prompt(policy.allow_private_ads, feedback_examples),
                },
                {"role": "user", "content": content_parts},
            ],
        }
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort

        endpoint = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        try:
            async with self._semaphore:
                session = await self._get_session()
                async with session.post(endpoint, json=payload, headers=headers) as resp:
                    raw_body = await resp.text()
                    if resp.status >= 500:
                        self._record_failure()
                        logger.warning("Ошибка DeepSeek API (%s): %s", resp.status, raw_body[:300])
                        return ModerationDecision(is_violation=False)
                    if resp.status >= 400:
                        logger.warning("Ошибка DeepSeek API (%s): %s", resp.status, raw_body[:300])
                        return ModerationDecision(is_violation=False)
                    data = _json_loads(raw_body)
        except Exception as exc:
            self._record_failure()
            logger.warning("Сбой обращения к DeepSeek API: %r", exc)
            return ModerationDecision(is_violation=False)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        self._record_success()
        choices = data.get("choices") or []
        if not choices:
            return ModerationDecision(is_violation=False)

        msg_content = choices[0].get("message", {}).get("content", "")
        verdict = parse_llm_verdict(msg_content)
        if not verdict:
            logger.debug("Не удалось распарсить JSON-ответ LLM: %s", msg_content[:200])
            return ModerationDecision(is_violation=False)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)

        decision = self._verdict_to_decision(verdict, policy, has_images=attached_images > 0)

        if cache_key and self._storage is not None:
            self._storage.set_llm_cache(cache_key, verdict)
        if self._storage is not None:
            self._storage.record_llm_metric(
                chat_id=snapshot.chat_id,
                model=self._model,
                cache_hit=False,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                is_violation=decision.is_violation,
                has_image=attached_images > 0,
            )

        return decision

    async def _prepare_image_url(
        self,
        url: str,
        image_fetcher: ImageFetcher | None,
    ) -> str | None:
        if not url:
            return None
        if url.startswith("data:image/"):
            return url
        if image_fetcher is not None:
            try:
                raw = await image_fetcher(url)
                if raw and len(raw) <= _MAX_IMAGE_BYTES:
                    scaled = await asyncio.to_thread(downscale_image_if_needed, raw)
                    mime = detect_image_mime(scaled)
                    b64 = base64.b64encode(scaled).decode("ascii")
                    return f"data:{mime};base64,{b64}"
                if raw and len(raw) > _MAX_IMAGE_BYTES:
                    logger.info("Изображение слишком велико для LLM (%s байт), пропуск.", len(raw))
                    return None
            except Exception as exc:
                logger.debug("Не удалось скачать изображение %s для LLM: %s", url, exc)
        if url.startswith("https://") or url.startswith("http://"):
            return url
        return None
