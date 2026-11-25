"""Поведенческий анализ: кросс-чат корреляция спама, песочница новичков и анти-рейд."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass

from rapidfuzz import fuzz

from bot.ad_filter import (
    MessageSnapshot,
    ModerationDecision,
    compute_simhash,
    is_domain_whitelisted,
    simhash_distance,
    strip_invisible,
)
from bot.config import ChatPolicy
from bot.media_analyzer import hamming_distance_hex
from bot.storage import ModerationStorage

_MAX_CROSS_CHAT_HISTORY = 5000


@dataclass(slots=True)
class _CrossChatRecord:
    ts: float
    chat_id: int
    user_id: int
    norm_text: str
    simhash: int
    phones: tuple[str, ...]
    domains: tuple[str, ...]
    phashes: tuple[str, ...]


class BehaviorEngine:
    """Управляет кросс-чат детектором, песочницей новичков и защитой от рейдов."""

    def __init__(self, storage: ModerationStorage) -> None:
        self._storage = storage
        self._cross_chat_history: deque[_CrossChatRecord] = deque(maxlen=_MAX_CROSS_CHAT_HISTORY)
        self._join_bursts: dict[int, deque[float]] = defaultdict(deque)
        self._raid_until: dict[int, float] = {}

    # --- Анти-рейд и песочница новичков ---

    def on_user_joined(
        self,
        chat_id: int,
        user_id: int,
        policy: ChatPolicy,
        *,
        now: float | None = None,
    ) -> bool:
        """Регистрирует нового участника и проверяет всплеск вступлений (анти-рейд)."""
        ts = now if now is not None else time.time()
        self._storage.record_newcomer(chat_id, user_id, joined_at=ts)

        if policy.raid_join_threshold <= 0 or policy.raid_window_seconds <= 0:
            return False

        joins = self._join_bursts[chat_id]
        cutoff = ts - policy.raid_window_seconds
        while joins and joins[0] < cutoff:
            joins.popleft()
        joins.append(ts)

        already_active = self.is_raid_active(chat_id, now=ts)
        if len(joins) >= policy.raid_join_threshold:
            self._raid_until[chat_id] = ts + max(30, policy.raid_duration_seconds)
            return not already_active
        return False

    def is_raid_active(self, chat_id: int, *, now: float | None = None) -> bool:
        ts = now if now is not None else time.time()
        until = self._raid_until.get(chat_id, 0.0)
        if until <= ts:
            self._raid_until.pop(chat_id, None)
            return False
        return True

    def set_raid_mode(
        self,
        chat_id: int,
        active: bool,
        duration_seconds: int = 300,
        *,
        now: float | None = None,
    ) -> None:
        ts = now if now is not None else time.time()
        if active:
            self._raid_until[chat_id] = ts + max(30, duration_seconds)
        else:
            self._raid_until.pop(chat_id, None)

    def is_in_sandbox(
        self,
        chat_id: int,
        user_id: int,
        policy: ChatPolicy,
        *,
        now: float | None = None,
    ) -> bool:
        """Возвращает True, если участник ещё не прошёл карантин новичка."""
        if policy.sandbox_hours <= 0 and policy.sandbox_messages <= 0:
            return False
        rec = self._storage.get_newcomer(chat_id, user_id)
        if rec is None:
            return False
        ts = now if now is not None else time.time()
        within_time = (ts - rec.joined_at) < policy.sandbox_hours * 3600
        under_msg_limit = rec.clean_messages < policy.sandbox_messages
        return within_time and under_msg_limit

    def mark_clean_message(self, chat_id: int, user_id: int) -> None:
        self._storage.increment_newcomer_clean(chat_id, user_id)

    # --- Кросс-чат корреляция (рассылка по нескольким группам) ---

    def check_cross_chat(
        self,
        snapshot: MessageSnapshot,
        policy: ChatPolicy,
        *,
        phones: tuple[str, ...] = (),
        domains: tuple[str, ...] = (),
        phashes: tuple[str, ...] = (),
        whitelist_domains: tuple[str, ...] | list[str] = (),
        now: float | None = None,
    ) -> ModerationDecision:
        """Отслеживает одинаковые/похожие рекламные рассылки и картинки в разных чатах сетки."""
        if policy.cross_chat_threshold < 2 or policy.cross_chat_window_seconds <= 0:
            return ModerationDecision(is_violation=False)

        ts = snapshot.timestamp if snapshot.timestamp > 0 else (now if now is not None else time.time())
        cutoff = ts - policy.cross_chat_window_seconds
        while self._cross_chat_history and self._cross_chat_history[0].ts < cutoff:
            self._cross_chat_history.popleft()

        norm_text = strip_invisible(snapshot.text).lower()
        simhash = compute_simhash(norm_text) if len(norm_text) >= 20 else 0
        filtered_domains = tuple(
            d for d in domains if d and not is_domain_whitelisted(d, whitelist_domains)
        )

        matched_chats: set[int] = {snapshot.chat_id}
        match_reasons: list[str] = []

        for prev in self._cross_chat_history:
            if prev.chat_id == snapshot.chat_id:
                continue

            hit = False
            if len(norm_text) >= 20 and len(prev.norm_text) >= 20:
                if simhash != 0 and prev.simhash != 0 and simhash_distance(simhash, prev.simhash) <= 5:
                    hit = True
                    match_reasons.append("дубль текста")
                elif fuzz.token_set_ratio(norm_text, prev.norm_text) >= policy.fuzzy_dup_ratio:
                    hit = True
                    match_reasons.append("похожий текст")

            if not hit and phones and prev.phones and (set(phones) & set(prev.phones)):
                hit = True
                match_reasons.append("совпадающий телефон")

            if not hit and filtered_domains and prev.domains and (set(filtered_domains) & set(prev.domains)):
                hit = True
                match_reasons.append("совпадающий домен")

            if not hit and phashes and prev.phashes:
                for cur_h in phashes:
                    if any(hamming_distance_hex(cur_h, prev_h) <= policy.phash_distance for prev_h in prev.phashes):
                        hit = True
                        match_reasons.append("копия картинки")
                        break

            if hit:
                matched_chats.add(prev.chat_id)

        self._cross_chat_history.append(
            _CrossChatRecord(
                ts=ts,
                chat_id=snapshot.chat_id,
                user_id=snapshot.user_id,
                norm_text=norm_text,
                simhash=simhash,
                phones=phones,
                domains=filtered_domains,
                phashes=phashes,
            )
        )

        if len(matched_chats) >= policy.cross_chat_threshold:
            detail = ", ".join(dict.fromkeys(match_reasons)) or "совпадение в нескольких чатах"
            return ModerationDecision(
                is_violation=True,
                category="ad",
                reason=f"кросс-чат рассылка ({detail} в {len(matched_chats)} чатах)",
                matched_rule="cross_chat_spam",
                score=8,
            )

        return ModerationDecision(is_violation=False)
