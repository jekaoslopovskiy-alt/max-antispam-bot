"""Раскрытие сокращателей ссылок и проверка репутации URL/доменов (Spamhaus DBL + Safe Browsing)."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

import aiohttp

from bot.ad_filter import extract_domain

logger = logging.getLogger(__name__)

SHORTENER_DOMAINS: frozenset[str] = frozenset(
    {
        "clck.ru",
        "vk.cc",
        "bit.ly",
        "tinyurl.com",
        "goo.su",
        "qps.ru",
        "t.co",
        "cutt.ly",
        "rb.gy",
        "is.gd",
        "u.to",
        "ya.cc",
        "vk.me",
        "shorturl.at",
    }
)

_CACHE_TTL_SECONDS = 3600.0
_MAX_CACHE_SIZE = 2048
_MAX_REDIRECT_HOPS = 5


@dataclass(slots=True)
class UrlCheckResult:
    """Результат проверки URL: раскрытый адрес и вердикт репутации."""

    original_url: str
    final_url: str
    final_domain: str
    is_malicious: bool = False
    threat_source: str = ""
    reason: str = ""


def _normalize_http_url(url: str) -> str:
    raw = url.strip()
    if "://" not in raw:
        return f"https://{raw}"
    return raw


def is_safe_public_host(host: str) -> bool:
    """Защита от SSRF: запрещает локальные, приватные и зарезервированные IP/хосты."""
    clean = host.strip().lower().rstrip(".")
    if not clean or clean in {"localhost", "localhost.localdomain"}:
        return False
    try:
        ip_obj = ipaddress.ip_address(clean)
        return ip_obj.is_global
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(clean, None)
    except OSError:
        return False

    for info in infos:
        addr = str(info[4][0])
        try:
            ip_obj = ipaddress.ip_address(addr)
            if not ip_obj.is_global:
                return False
        except ValueError:
            return False
    return True


def _is_spamhaus_hit_ip(ip_str: str) -> bool:
    """Проверяет ответ Spamhaus DBL: 127.0.1.2..199 = угроза, 127.0.1.255 / 127.255.* = отказ."""
    parts = ip_str.split(".")
    if len(parts) != 4:
        return False
    try:
        octets = [int(p) for p in parts]
    except ValueError:
        return False
    return octets[0] == 127 and octets[1] == 0 and octets[2] == 1 and 2 <= octets[3] <= 199


class UrlChecker:
    """Асинхронный проверяльщик ссылок: unshortener, Spamhaus DBL и Google Safe Browsing."""

    def __init__(
        self,
        safe_browsing_api_key: str | None = None,
        timeout_seconds: float = 3.5,
    ) -> None:
        self._gsb_key = (safe_browsing_api_key or "").strip() or None
        self._timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self._session: aiohttp.ClientSession | None = None
        self._unshorten_cache: dict[str, tuple[float, str]] = {}
        self._dnsbl_cache: dict[str, tuple[float, bool]] = {}

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=20, ttl_dns_cache=300)
            self._session = aiohttp.ClientSession(
                timeout=self._timeout,
                connector=connector,
                cookie_jar=aiohttp.DummyCookieJar(),
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    @staticmethod
    def _set_bounded(cache: dict[str, tuple[float, Any]], key: str, value: Any, now: float) -> None:
        if len(cache) >= _MAX_CACHE_SIZE:
            cutoff = now - _CACHE_TTL_SECONDS
            expired = [k for k, (ts, _) in cache.items() if ts < cutoff]
            for k in expired:
                del cache[k]
            if len(cache) >= _MAX_CACHE_SIZE:
                oldest = sorted(cache.items(), key=lambda item: item[1][0])[: _MAX_CACHE_SIZE // 4]
                for k, _ in oldest:
                    del cache[k]
        cache[key] = (now, value)

    async def unshorten(self, url: str) -> str:
        """Разворачивает сокращённую ссылку с защитой от SSRF и без сохранения cookies."""
        normalized = _normalize_http_url(url)
        domain = extract_domain(normalized)
        if domain not in SHORTENER_DOMAINS:
            return normalized

        now = time.monotonic()
        cached = self._unshorten_cache.get(normalized)
        if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
            return cached[1]

        current = normalized
        session = await self._get_session()

        try:
            for _ in range(_MAX_REDIRECT_HOPS):
                parsed = urlparse(current)
                if parsed.scheme not in {"http", "https"}:
                    break
                host = (parsed.hostname or "").lower()
                if not await asyncio.to_thread(is_safe_public_host, host):
                    logger.warning("URL_UNSHORTEN_SSRF_BLOCKED url=%s host=%s", current, host)
                    break

                async with session.head(current, allow_redirects=False) as resp:
                    if resp.status == 405:
                        async with session.get(current, allow_redirects=False) as get_resp:
                            loc = get_resp.headers.get("Location")
                            if get_resp.status in {301, 302, 303, 307, 308} and loc:
                                current = urljoin(current, loc)
                                continue
                            break
                    loc = resp.headers.get("Location")
                    if resp.status in {301, 302, 303, 307, 308} and loc:
                        current = urljoin(current, loc)
                        continue
                    break
        except Exception as exc:
            logger.debug("Ошибка раскрытия ссылки %s: %s", normalized, exc)

        self._set_bounded(self._unshorten_cache, normalized, current, now)
        return current

    async def check_dnsbl_spamhaus(self, domain: str) -> bool:
        """Проверяет домен по Spamhaus DBL (без ложных срабатываний на 127.255.255.*)."""
        clean = domain.strip().lower().rstrip(".")
        if not clean or "." not in clean:
            return False

        now = time.monotonic()
        cached = self._dnsbl_cache.get(clean)
        if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
            return cached[1]

        hit = False
        try:
            loop = asyncio.get_running_loop()
            infos = await asyncio.wait_for(
                loop.getaddrinfo(f"{clean}.dbl.spamhaus.org", None),
                timeout=2.0,
            )
            for info in infos:
                addr = str(info[4][0])
                if _is_spamhaus_hit_ip(addr):
                    hit = True
                    break
        except (OSError, TimeoutError):
            hit = False

        self._set_bounded(self._dnsbl_cache, clean, hit, now)
        return hit

    async def check_safe_browsing(self, urls: list[str]) -> set[str]:
        """Проверяет URL через Google Safe Browsing v4, если задан API-ключ."""
        if not self._gsb_key or not urls:
            return set()

        endpoint = f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={self._gsb_key}"
        payload = {
            "client": {"clientId": "max-anti-spam-bot", "clientVersion": "1.0"},
            "threatInfo": {
                "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE"],
                "platformTypes": ["ANY_PLATFORM"],
                "threatEntryTypes": ["URL"],
                "threatEntries": [{"url": _normalize_http_url(u)} for u in urls[:10]],
            },
        }
        try:
            session = await self._get_session()
            async with session.post(endpoint, json=payload) as resp:
                if resp.status >= 400:
                    return set()
                data = await resp.json()
                matches = data.get("matches") or []
                return {
                    str(m.get("threat", {}).get("url", ""))
                    for m in matches
                    if m.get("threat", {}).get("url")
                }
        except Exception as exc:
            logger.debug("Ошибка Google Safe Browsing: %s", exc)
            return set()

    async def inspect_urls(
        self,
        urls: list[str],
        *,
        enable_unshorten: bool = True,
        enable_dnsbl: bool = True,
    ) -> list[UrlCheckResult]:
        """Раскрывает сокращённые ссылки и проверяет репутацию конечных доменов."""
        if not urls:
            return []

        unique_urls = list(dict.fromkeys(urls[:8]))
        if enable_unshorten:
            resolved_urls = list(await asyncio.gather(*(self.unshorten(u) for u in unique_urls)))
        else:
            resolved_urls = [_normalize_http_url(u) for u in unique_urls]

        gsb_bad: set[str] = set()
        if self._gsb_key:
            gsb_bad = await self.check_safe_browsing(resolved_urls)

        if enable_dnsbl:
            domains = [extract_domain(u) for u in resolved_urls]
            dnsbl_flags = list(await asyncio.gather(*(self.check_dnsbl_spamhaus(d) for d in domains)))
        else:
            dnsbl_flags = [False] * len(resolved_urls)

        results: list[UrlCheckResult] = []
        for orig, final_url, is_dbl in zip(unique_urls, resolved_urls, dnsbl_flags, strict=True):
            final_domain = extract_domain(final_url)
            if final_url in gsb_bad or orig in gsb_bad:
                results.append(
                    UrlCheckResult(
                        original_url=orig,
                        final_url=final_url,
                        final_domain=final_domain,
                        is_malicious=True,
                        threat_source="google_safe_browsing",
                        reason=f"опасная/фишинговая ссылка ({final_domain})",
                    )
                )
            elif is_dbl:
                results.append(
                    UrlCheckResult(
                        original_url=orig,
                        final_url=final_url,
                        final_domain=final_domain,
                        is_malicious=True,
                        threat_source="spamhaus_dbl",
                        reason=f"домен в базе спама/фишинга ({final_domain})",
                    )
                )
            else:
                results.append(
                    UrlCheckResult(
                        original_url=orig,
                        final_url=final_url,
                        final_domain=final_domain,
                    )
                )
        return results
