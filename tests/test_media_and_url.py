"""Тесты медиа-анализатора (pHash, QR-коды) и проверки URL (SSRF, unshortener, Spamhaus DBL)."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image, ImageDraw

from bot.media_analyzer import LocalOcrRunner, compute_phash, decode_qr_codes, hamming_distance_hex
from bot.url_checker import UrlChecker, _is_spamhaus_hit_ip, is_safe_public_host


def _make_banner_bytes(quality: int = 95, size: tuple[int, int] = (200, 100)) -> bytes:
    img = Image.new("RGB", (200, 100), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 90, 90], fill=(220, 40, 40))
    draw.rectangle([110, 20, 190, 80], fill=(30, 80, 200))
    if size != (200, 100):
        img = img.resize(size)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def test_phash_invariant_to_recompression_and_resize():
    orig = _make_banner_bytes(quality=95, size=(200, 100))
    recompressed = _make_banner_bytes(quality=40, size=(120, 60))
    different = Image.new("RGB", (200, 100), color=(10, 10, 10))
    draw = ImageDraw.Draw(different)
    for x in range(0, 200, 20):
        draw.line([(x, 0), (200 - x, 100)], fill=(255, 255, 255), width=4)
    buf = BytesIO()
    different.save(buf, format="PNG")

    h_orig = compute_phash(orig)
    h_recomp = compute_phash(recompressed)
    h_diff = compute_phash(buf.getvalue())

    assert len(h_orig) == 16
    assert hamming_distance_hex(h_orig, h_recomp) <= 4
    assert hamming_distance_hex(h_orig, h_diff) > 8


def test_decode_qr_codes_handles_valid_and_plain_images():
    plain = _make_banner_bytes()
    assert decode_qr_codes(plain) == ()

    # Мокаем cv2.QRCodeDetector для детерминированного теста извлечения QR без генератора QR
    with patch("bot.media_analyzer.cv2.QRCodeDetector") as mock_det_cls:
        det = mock_det_cls.return_value
        det.detectAndDecodeMulti.return_value = (True, ("https://t.me/spam_qr_bot",), None, None)
        res = decode_qr_codes(plain)
        assert res == ("https://t.me/spam_qr_bot",)


def test_ssrf_and_spamhaus_ip_validation():
    assert not is_safe_public_host("localhost")
    assert not is_safe_public_host("127.0.0.1")
    assert not is_safe_public_host("192.168.1.1")
    assert not is_safe_public_host("10.0.0.5")

    assert _is_spamhaus_hit_ip("127.0.1.2")
    assert _is_spamhaus_hit_ip("127.0.1.102")
    # Коды отказа публичного DNS не должны считаться угрозой
    assert not _is_spamhaus_hit_ip("127.0.1.255")
    assert not _is_spamhaus_hit_ip("127.255.255.254")
    assert not _is_spamhaus_hit_ip("127.255.255.255")


@pytest.mark.asyncio
async def test_url_checker_unshorten_and_dnsbl():
    checker = UrlChecker()

    resp1 = MagicMock()
    resp1.status = 301
    resp1.headers = {"Location": "https://evil-promo.ru/sale"}
    cm1 = MagicMock()
    cm1.__aenter__ = AsyncMock(return_value=resp1)
    cm1.__aexit__ = AsyncMock(return_value=False)

    resp2 = MagicMock()
    resp2.status = 200
    resp2.headers = {}
    cm2 = MagicMock()
    cm2.__aenter__ = AsyncMock(return_value=resp2)
    cm2.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.closed = False
    session.head = MagicMock(side_effect=[cm1, cm2])
    session.close = AsyncMock()
    checker._session = session

    with (
        patch("bot.url_checker.is_safe_public_host", return_value=True),
        patch.object(checker, "check_dnsbl_spamhaus", AsyncMock(return_value=True)),
    ):
        results = await checker.inspect_urls(["https://clck.ru/abc123"], enable_unshorten=True, enable_dnsbl=True)

    assert len(results) == 1
    assert results[0].final_url == "https://evil-promo.ru/sale"
    assert results[0].final_domain == "evil-promo.ru"
    assert results[0].is_malicious is True
    assert results[0].threat_source == "spamhaus_dbl"


def test_local_ocr_runner_uses_ppocrv5_cyrillic_and_falls_back_on_value_error():
    fake_engine = MagicMock(return_value=SimpleNamespace(txts=("СКИДКА 20%",), scores=(0.91,)))
    fake_rapidocr = SimpleNamespace(
        RapidOCR=MagicMock(return_value=fake_engine),
        LangRec=SimpleNamespace(CYRILLIC="cyrillic"),
        ModelType=SimpleNamespace(MOBILE="mobile"),
        OCRVersion=SimpleNamespace(PPOCRV5="PP-OCRv5"),
    )
    with patch.dict("sys.modules", {"rapidocr": fake_rapidocr}):
        runner = LocalOcrRunner()
        text = runner.extract_text(b"fake-img")

    assert text == "СКИДКА 20%"
    fake_rapidocr.RapidOCR.assert_called_once_with(
        params={
            "Rec.ocr_version": "PP-OCRv5",
            "Rec.model_type": "mobile",
            "Rec.lang_type": "cyrillic",
        }
    )

    bad_engine = MagicMock(side_effect=ValueError("Unsupported rec.lang_type"))
    default_engine = MagicMock(return_value=SimpleNamespace(txts=("FALLBACK",), scores=(0.85,)))
    fake_rapidocr_fallback = SimpleNamespace(
        RapidOCR=MagicMock(side_effect=[bad_engine, default_engine]),
        LangRec=SimpleNamespace(CYRILLIC="cyrillic"),
        ModelType=SimpleNamespace(MOBILE="mobile"),
        OCRVersion=SimpleNamespace(PPOCRV5="PP-OCRv5"),
    )
    with patch.dict("sys.modules", {"rapidocr": fake_rapidocr_fallback}):
        runner = LocalOcrRunner()
        text = runner.extract_text(b"fake-img")

    assert text == "FALLBACK"
    assert fake_rapidocr_fallback.RapidOCR.call_count == 2
