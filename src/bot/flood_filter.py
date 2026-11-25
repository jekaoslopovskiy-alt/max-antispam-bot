"""Детектор флуда: частые сообщения, точные/нечёткие дубли, длинные простыни, капс и спам стикерами."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from rapidfuzz import fuzz

from bot.ad_filter import MessageSnapshot, ModerationDecision, strip_invisible
from bot.config import ChatPolicy

_REPEATED_CHAR_RE = re.compile(r"(.)\1{14,}", re.DOTALL)
_MAX_TRACKED_KEYS = 4000


@dataclass(slots=True)
class _MsgRecord:
    ts: float
    norm_text: str
    is_media_burst: bool


class FloodDetector:
    """In-memory трекер частоты сообщений, точных и нечётких дубликатов в разрезе (chat_id, user_id)."""

    def __init__(self) -> None:
        self._history: dict[tuple[int, int], deque[_MsgRecord]] = defaultdict(deque)

    def _prune_stale_keys(self, cutoff_keep: float) -> None:
        stale = [k for k, dq in self._history.items() if not dq or dq[-1].ts < cutoff_keep]
        for k in stale:
            del self._history[k]

    def check_flood(
        self,
        snapshot: MessageSnapshot,
        policy: ChatPolicy,
        *,
        now: float | None = None,
    ) -> ModerationDecision:
        """Проверяет сообщение на все виды флуда и обновляет окно истории."""
        ts = snapshot.timestamp if snapshot.timestamp > 0 else (now if now is not None else time.monotonic())
        key = (snapshot.chat_id, snapshot.user_id)
        cleaned = strip_invisible(snapshot.text)

        # 1. Проверка длины и числа переносов строк
        if policy.max_message_length > 0 and len(snapshot.text) > policy.max_message_length:
            return ModerationDecision(
                is_violation=True,
                category="flood",
                reason=f"слишком длинное сообщение ({len(snapshot.text)} > {policy.max_message_length} симв.)",
                matched_rule="max_length",
                score=5,
            )

        if snapshot.text.count("\n") > 25:
            return ModerationDecision(
                is_violation=True,
                category="flood",
                reason="флуд переносами строк",
                matched_rule="excessive_newlines",
                score=4,
            )

        # 2. Повторяющиеся символы
        if _REPEATED_CHAR_RE.search(cleaned):
            return ModerationDecision(
                is_violation=True,
                category="flood",
                reason="флуд повторяющимися символами",
                matched_rule="repeated_chars",
                score=4,
            )

        # 3. Избыточный CAPS LOCK
        letters = [ch for ch in cleaned if ch.isalpha()]
        if len(letters) >= 20:
            upper_count = sum(1 for ch in letters if ch.isupper())
            caps_ratio = upper_count / len(letters)
            if caps_ratio >= policy.max_caps_ratio:
                return ModerationDecision(
                    is_violation=True,
                    category="flood",
                    reason="злоупотребление CAPS LOCK",
                    matched_rule="caps_flood",
                    score=3,
                )

        # 4. Скользящее окно по частоте, дубликатам и стикер/медиа-флуду
        max_keep_window = max(policy.flood_window_seconds, policy.duplicate_window_seconds, 60)
        cutoff_keep = ts - max_keep_window
        if len(self._history) > _MAX_TRACKED_KEYS:
            self._prune_stale_keys(cutoff_keep)

        history = self._history[key]
        while history and history[0].ts < cutoff_keep:
            history.popleft()

        norm_text = cleaned.lower()
        is_media_burst = not norm_text and bool(snapshot.attachment_types)

        history.append(_MsgRecord(ts=ts, norm_text=norm_text, is_media_burst=is_media_burst))

        # 4a. Rate-limit сообщений
        if policy.flood_max_messages > 0 and policy.flood_window_seconds > 0:
            rate_cutoff = ts - policy.flood_window_seconds
            recent_count = sum(1 for item in history if item.ts >= rate_cutoff)
            if recent_count > policy.flood_max_messages:
                return ModerationDecision(
                    is_violation=True,
                    category="flood",
                    reason=(
                        f"слишком частые сообщения ({recent_count} за "
                        f"{policy.flood_window_seconds} сек.)"
                    ),
                    matched_rule="rate_limit",
                    score=5,
                )

        # 4b. Повторяющиеся одинаковые и нечёткие (вариативные) сообщения
        if norm_text and len(norm_text) >= 4 and policy.duplicate_limit > 0:
            dup_cutoff = ts - policy.duplicate_window_seconds
            exact_count = 0
            fuzzy_count = 0
            for item in history:
                if item.ts < dup_cutoff or not item.norm_text:
                    continue
                if item.norm_text == norm_text:
                    exact_count += 1
                    fuzzy_count += 1
                elif (
                    len(norm_text) >= 12
                    and len(item.norm_text) >= 12
                    and fuzz.token_set_ratio(norm_text, item.norm_text) >= policy.fuzzy_dup_ratio
                ):
                    fuzzy_count += 1

            if exact_count >= policy.duplicate_limit:
                return ModerationDecision(
                    is_violation=True,
                    category="flood",
                    reason=f"повторение одинакового сообщения ({exact_count} раз)",
                    matched_rule="duplicate_text",
                    score=5,
                )
            if fuzzy_count >= policy.duplicate_limit:
                return ModerationDecision(
                    is_violation=True,
                    category="flood",
                    reason=f"повторение похожего сообщения ({fuzzy_count} раз)",
                    matched_rule="fuzzy_duplicate",
                    score=5,
                )

        # 4c. Серия стикеров/вложений без текста подряд
        if is_media_burst and policy.flood_window_seconds > 0:
            media_limit = max(3, policy.flood_max_messages - 1)
            rate_cutoff = ts - policy.flood_window_seconds
            media_count = sum(
                1 for item in history if item.ts >= rate_cutoff and item.is_media_burst
            )
            if media_count > media_limit:
                return ModerationDecision(
                    is_violation=True,
                    category="flood",
                    reason=f"флуд стикерами/вложениями ({media_count} за {policy.flood_window_seconds} сек.)",
                    matched_rule="media_burst",
                    score=4,
                )

        return ModerationDecision(is_violation=False)

    def clear_chat(self, chat_id: int) -> None:
        """Очищает кэш флуда для чата."""
        for key in [k for k in self._history if k[0] == chat_id]:
            del self._history[key]
