# MAX Anti-Spam & News Routing Bot

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Asyncio](https://img.shields.io/badge/Asyncio-maxapi-00A67E)
![SQLite](https://img.shields.io/badge/SQLite-Storage-003B57?logo=sqlite&logoColor=white)
![ML](https://img.shields.io/badge/ML-TF--IDF%20%2B%20OCR%20%2B%20Vision-FF6F00)
![Tests](https://img.shields.io/badge/Tests-pytest%20%2B%20hypothesis-0A9EDC?logo=pytest&logoColor=white)

Асинхронный бот-модератор на Python для мессенджера **MAX** с **5-уровневой защитой от спама и рекламы** (включая баннеры без текста и QR-коды), локальным ML/OCR, RAG по истории разметки редакции и автоматической маршрутизацией новостей по городским чатам.

---

## Архитектура защиты

```mermaid
flowchart LR
    MSG["Сообщение / медиа / вступление"] --> L1["1. Анти-обход и флуд (Unicode NFKC, Zalgo, лимиты)"]
    L1 --> L2["2. Поведение и анти-рейд (SimHash, песочница, Local CAS)"]
    L2 --> L3["3. Медиа (dHash/pHash, QR-код, PP-OCRv5 ONNX)"]
    L3 --> L4["4. Локальный ML (TF-IDF + LogisticRegression)"]
    L4 -->|Пограничный кейс| L5["5. RAG + Vision LLM (DeepSeek / OpenAI-compatible)"]
    L4 -->|Очевидный спам| ACT["Удаление + карточка в Редакцию"]
    L5 -->|Спам / реклама| ACT
    ACT --> FB["Обратная связь (4 кнопки) -> дообучение ML и кэш"]
```

---

## Ключевые возможности

### 1. Поведенческий анализ и защита от рейдов (`behavior.py`, `storage.py`)
- **Кросс-чат корреляция:** выявление массовой рассылки похожих текстов (`SimHash` + `rapidfuzz`), телефонов, доменов и изображений (`pHash`) по всей сетке чатов.
- **Песочница новичков и анти-рейд:** автоматическое усиление защиты при резком наплыве вступлений и ручное управление (`/raid on|off`).
- **Local CAS:** общий межчатовый чёрный список спамеров.

### 2. Анализ медиа и изображений (`media_analyzer.py`)
- **Перцептивное хеширование (`dHash` / `pHash`):** мгновенная блокировка копий ранее размеченных баннеров без повторных запросов к LLM.
- **QR-декодер (`OpenCV`):** извлечение ссылок из QR-кодов и проверка доменов.
- **Кириллический OCR (`RapidOCR` + `PP-OCRv5` на `ONNX Runtime`):** быстрое локальное распознавание текста на CPU перед Vision LLM.

### 3. Локальный ML, RAG и экономия токенов (`ml_engine.py`, `llm_classifier.py`)
- **Самообучаемый локальный классификатор (`TF-IDF + LogisticRegression`):** мгновенная фильтрация и дообучение по кнопкам модераторов.
- **RAG по прецедентам редакции:** в промпт LLM подмешиваются похожие ранее размеченные примеры.
- **Кэш вердиктов в SQLite (`llm_cache`)** и поддержка `LLM_REASONING_EFFORT` для отключения лишнего thinking-режима на шлюзах.

### 4. Защита от обходов и репутация URL (`ad_filter.py`, `url_checker.py`)
- Нормализация `Unicode NFKC`, очистка `Zalgo`, обведённых символов, смешанных алфавитов и транслита.
- Безопасное раскрытие сокращателей (`clck.ru`, `vk.cc`, `bit.ly` и др.) с защитой от SSRF, проверкой по **Spamhaus DBL** и опциональным **Google Safe Browsing v4**.

### 5. Автоотбор и городская маршрутизация новостей (`news_forwarder.py`)
- Автоматический отбор региональных новостей из канала MAX и распределение по городским чатам с правилами дайджестов.
- Централизованное управление из закрытого чата `EDITORIAL_CHAT_ID` с метриками (`/metrics`).

---

## Стек технологий

| Категория | Технологии |
| --- | --- |
| **Рантайм** | Python 3.12+, `asyncio`, `maxapi` |
| **Хранение** | SQLite (состояние, кэш LLM, Local CAS, история разметки) |
| **ML / OCR / Vision** | `scikit-learn` (TF-IDF + LogReg), `RapidOCR` (`PP-OCRv5`), `ONNX Runtime`, `OpenCV`, `Pillow`, `rapidfuzz` |
| **LLM** | DeepSeek / OpenAI-compatible API (текст + Vision) |
| **Качество и CI** | `pytest`, `pytest-asyncio`, `hypothesis`, `ruff`, `mypy`, GitHub Actions |

---

## Структура проекта

```text
.
├── .github/workflows/ci.yml    # GitHub Actions: проверка синтаксиса
├── run_bot.py                  # Точка входа
├── scripts/
│   └── windows/                # start_bot.bat, stop_bot.bat и скрытый автозапуск (autostart_hidden.vbs)
├── src/bot/
│   ├── main.py                 # Инициализация и жизненный цикл бота
│   ├── config.py               # Конфигурация и валидация из .env
│   ├── handlers.py             # Обработчики сообщений, вступлений и кнопок Редакции
│   ├── news_forwarder.py       # Автоотбор и городская маршрутизация новостей
│   ├── ad_filter.py            # Анти-обход и эвристический фильтр рекламы
│   ├── flood_filter.py         # Флуд-контроль, анти-капс и лимиты длины
│   ├── behavior.py             # Кросс-чат корреляция, песочница, анти-рейд, CAS
│   ├── media_analyzer.py       # pHash/dHash, QR-декодер, PP-OCRv5
│   ├── ml_engine.py            # Локальный TF-IDF классификатор и RAG-поиск
│   ├── llm_classifier.py       # DeepSeek / OpenAI-compatible API, reasoning_effort и кэш
│   ├── url_checker.py          # Раскрытие сокращателей, SSRF-защита, DNSBL, Safe Browsing
│   └── storage.py              # Работа с SQLite
├── tests/                      # Юнит-, интеграционные и property-based тесты
├── pyproject.toml              # Конфигурация ruff и mypy
├── pytest.ini                  # Конфигурация pytest
├── requirements.txt            # Основные зависимости
├── requirements-dev.txt        # Зависимости для тестов и линтинга
└── .env.example                # Шаблон переменных окружения (без секретов)
```

---

## Быстрый старт

```powershell
git clone https://github.com/jekaoslopovskiy-alt/max-antispam-bot.git
cd max-antispam-bot
cp .env.example .env
# Заполните MAX_BOT_TOKEN, EDITORIAL_CHAT_ID и OPENAI_API_KEY в .env

python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python.exe -u run_bot.py
```

### Тесты
```powershell
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\pytest.exe -v
```
