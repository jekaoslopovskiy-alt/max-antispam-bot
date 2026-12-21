"""Анализатор изображений: перцептивный хеш (dHash/pHash), декодер QR-кодов и локальный OCR."""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image

from bot.ad_filter import MessageSnapshot, extract_urls

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ImageAnalysis:
    """Результат локального анализа одного изображения."""

    phash: str
    qr_texts: tuple[str, ...] = ()
    qr_urls: tuple[str, ...] = ()
    ocr_text: str = ""


def compute_phash(image_bytes: bytes) -> str:
    """Вычисляет 64-битный перцептивный dHash изображения в виде 16-символьной hex-строки."""
    if not image_bytes:
        return ""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            arr = np.asarray(gray, dtype=np.int16)
    except Exception as exc:
        logger.debug("Ошибка вычисления pHash: %s", exc)
        return ""

    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Расстояние Хэмминга между двумя 16-символьными hex-хешами."""
    if not h1 or not h2:
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def decode_qr_codes(image_bytes: bytes) -> tuple[str, ...]:
    """Декодирует все QR-коды с изображения с помощью OpenCV."""
    if not image_bytes:
        return ()
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return ()

    detector = cv2.QRCodeDetector()
    decoded: list[str] = []
    try:
        ok, infos, _, _ = detector.detectAndDecodeMulti(img)
        if ok and infos:
            for item in infos:
                cleaned = (item or "").strip()
                if cleaned and cleaned not in decoded:
                    decoded.append(cleaned)
    except Exception as exc:
        logger.debug("Ошибка detectAndDecodeMulti QR: %s", exc)

    if not decoded:
        try:
            text, _, _ = detector.detectAndDecode(img)
            cleaned = (text or "").strip()
            if cleaned:
                decoded.append(cleaned)
        except Exception as exc:
            logger.debug("Ошибка detectAndDecode QR: %s", exc)

    return tuple(decoded)


class LocalOcrRunner:
    """Ленивая потокобезопасная обёртка вокруг RapidOCR с поддержкой кириллицы."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine: Any = None
        self._init_attempted = False
        self._fallback_attempted = False

    def _build_engine(self) -> Any:
        import rapidocr

        rapid_ocr_cls = rapidocr.RapidOCR
        lang_rec = getattr(rapidocr, "LangRec", None)
        model_type = getattr(rapidocr, "ModelType", None)
        ocr_version = getattr(rapidocr, "OCRVersion", None)

        candidates: list[dict[str, Any] | None] = []
        if (
            lang_rec is not None
            and hasattr(lang_rec, "CYRILLIC")
            and model_type is not None
            and hasattr(model_type, "MOBILE")
            and ocr_version is not None
            and hasattr(ocr_version, "PPOCRV5")
        ):
            # PP-OCRv6 small в rapidocr>=3.10 не поддерживает кириллицу — явно выбираем PP-OCRv5.
            candidates.append(
                {
                    "Rec.ocr_version": ocr_version.PPOCRV5,
                    "Rec.model_type": model_type.MOBILE,
                    "Rec.lang_type": lang_rec.CYRILLIC,
                }
            )
        if lang_rec is not None and hasattr(lang_rec, "CYRILLIC"):
            candidates.append({"Rec.lang_type": lang_rec.CYRILLIC})
        candidates.append(None)

        last_exc: Exception | None = None
        for params in candidates:
            try:
                return rapid_ocr_cls() if params is None else rapid_ocr_cls(params=params)
            except Exception as exc:
                last_exc = exc
                logger.debug("RapidOCR init fallback (%s): %s", params, exc)

        if last_exc is not None:
            raise last_exc
        return rapid_ocr_cls()

    def _ensure_engine(self) -> Any:
        if self._init_attempted:
            return self._engine
        with self._lock:
            if self._init_attempted:
                return self._engine
            self._init_attempted = True
            try:
                self._engine = self._build_engine()
            except Exception as exc:
                logger.warning("Локальный OCR недоступен (будет использован только Vision LLM): %s", exc)
                self._engine = None
        return self._engine

    def _run_with_fallback(self, engine: Any, image_bytes: bytes) -> Any:
        try:
            return engine(image_bytes)
        except ValueError as exc:
            with self._lock:
                if self._fallback_attempted:
                    raise
                self._fallback_attempted = True
                logger.warning("RapidOCR config rejected at runtime (%s), switching to default", exc)
                from rapidocr import RapidOCR

                self._engine = RapidOCR()
                fallback_engine = self._engine
            return fallback_engine(image_bytes)

    def extract_text(self, image_bytes: bytes) -> str:
        """Извлекает распознанный текст с изображения (или '' при ошибке/отсутствии текста)."""
        if not image_bytes:
            return ""
        engine = self._ensure_engine()
        if engine is None:
            return ""
        try:
            result = self._run_with_fallback(engine, image_bytes)
        except Exception as exc:
            logger.debug("Ошибка OCR при распознавании фото: %s", exc)
            return ""

        txts = getattr(result, "txts", None) or ()
        scores = getattr(result, "scores", None) or ()
        lines: list[str] = []
        for idx, txt in enumerate(txts):
            cleaned = str(txt).strip()
            if not cleaned:
                continue
            if idx < len(scores) and scores[idx] is not None and float(scores[idx]) < 0.5:
                continue
            lines.append(cleaned)
        return " ".join(lines)


class MediaAnalyzer:
    """Объединяет pHash, QR-декодирование и локальный OCR с ограничением параллелизма."""

    def __init__(
        self,
        ocr_runner: LocalOcrRunner | None = None,
        *,
        max_concurrency: int = 2,
    ) -> None:
        self._ocr = ocr_runner or LocalOcrRunner()
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))

    def _analyze_sync(self, image_bytes: bytes, *, enable_ocr: bool) -> ImageAnalysis:
        phash = compute_phash(image_bytes)
        qr_texts = decode_qr_codes(image_bytes)
        qr_urls: list[str] = []
        if qr_texts:
            dummy = MessageSnapshot(chat_id=0, user_id=0, message_id="qr", text=" ".join(qr_texts))
            qr_urls = extract_urls(dummy)
            for item in qr_texts:
                if (item.startswith("http://") or item.startswith("https://")) and item not in qr_urls:
                    qr_urls.append(item)

        ocr_text = self._ocr.extract_text(image_bytes) if enable_ocr else ""
        return ImageAnalysis(
            phash=phash,
            qr_texts=qr_texts,
            qr_urls=tuple(qr_urls),
            ocr_text=ocr_text,
        )

    async def analyze(self, image_bytes: bytes, *, enable_ocr: bool = True) -> ImageAnalysis:
        """Асинхронно анализирует изображение в пуле потоков с семафором."""
        async with self._semaphore:
            return await asyncio.to_thread(self._analyze_sync, image_bytes, enable_ocr=enable_ocr)
