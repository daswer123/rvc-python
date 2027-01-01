<div align="center">

# RVC Python

[English](README.md) | **Русский**

[![PyPI version](https://img.shields.io/pypi/v/rvc-python?color=blue)](https://pypi.org/project/rvc-python/)
[![Python](https://img.shields.io/badge/python-3.9%20--%203.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B%20%7C%20CUDA%20%7C%20Blackwell-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Замена голоса через RVC без тяжёлого веб-интерфейса.**  
Запускай из терминала, подключай в 5 строках Python или поднимай готовый HTTP-сервер на FastAPI за секунды.

</div>

| | | |
|---|---|---|
| **[Быстрый старт](#быстрый-старт)**<br>Терминал, Python и HTTP API за 30 секунд | **[Установка](#установка)**<br>CPU, NVIDIA CUDA, Blackwell RTX 50xx и Docker | **[HTTP API](#http-api)**<br>REST-эндпоинты, Swagger `/docs`, смена моделей на лету |
| **[Структура моделей](#структура-моделей)**<br>Положи `.pth` + `.index` в папку и работай | **[Параметры и тюнинг](#параметры)**<br>Тон, RMVPE/Harvest, индекс, защита согласных | **[Заметки по платформам](#заметки-по-платформам)**<br>PyTorch 2.6+, Python 3.11/3.12, macOS MPS |

---

## Зачем нужен `rvc-python`?

| Обычный RVC WebUI | `rvc-python` |
|---|---|
| Тяжёлый Gradio-интерфейс, завязанный на ручные клики | Консоль (**CLI**), **Python-библиотека** и **FastAPI-сервер** в одном пакете |
| Перезагружает веса или ломается при пакетном вызове в цикле | Загрузил модель **один раз** в память — обработал сотни файлов или запросов |
| Падает на PyTorch 2.6+ (`weights_only`) и прячет реальную ошибку | Совместимая загрузка чекпоинтов **PyTorch 2.6+** и внятные тексты ошибок |
| Мучительная сборка окружения под новые видеокарты | Готовый **Docker** для CPU и NVIDIA CUDA (включая **Blackwell RTX 50xx**) |

---

## Быстрый старт

**Из терминала (один файл или целая папка):**
```bash
rvc-python cli -i input.wav -o output.wav -mp models/voice/voice.pth -de cuda:0
```

**Из Python (загрузил один раз — конвертируешь сколько угодно):**
```python
from rvc_python import RVCInference

rvc = RVCInference(device="cuda:0")
rvc.load_model("models/voice/voice.pth")
rvc.set_params(f0method="rmvpe", f0up_key=0, protect=0.33)
rvc.infer_file("input.wav", "output.wav")
```

**Как HTTP-сервер (для ботов, TTS-связок и внешних сервисов):**
```bash
rvc-python api -p 5050 -l -de cuda:0 -md ./rvc_models
# Интерактивная документация Swagger UI: http://localhost:5050/docs
```

*(Команды `rvc-python` и `python -m rvc_python` полностью взаимозаменяемы.)*

---

## Установка

### 1. Базовая установка (CPU)

Для работы `fairseq` из коробки рекомендуется **Python 3.10**:

```bash
python3.10 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install rvc-python
```

### 2. Видеокарты NVIDIA (CUDA и Blackwell RTX 50xx)

Поставь пакет и подтяни нужную сборку PyTorch с поддержкой CUDA:

```bash
pip install rvc-python

# CUDA 12.8 (NVIDIA Blackwell RTX 50xx, Ada RTX 40xx, Ampere RTX 30xx)
pip install --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# Или CUDA 12.4 для более старых драйверов
pip install --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 3. Python 3.11 / 3.12

Оригинальный пакет `fairseq==0.12.2` на PyPI поддерживает только Python ≤3.10. На Python 3.11+ поставь `rvc-python` и обновлённый форк `fairseq` для работы HuBERT:

```bash
pip install rvc-python
pip install git+https://github.com/One-sixth/fairseq.git
```

### 4. Docker (CPU и NVIDIA Blackwell)

Без ручной возни с версиями Python и CUDA:

```bash
# HTTP-сервер на CPU (порт 5050)
docker compose up --build

# HTTP-сервер на NVIDIA GPU (CUDA 12.8, включая RTX 50xx Blackwell)
docker compose --profile gpu up --build
```

Положи голосовые модели в `./rvc_models/` — контейнер подключит папку автоматически.

---

## Примеры использования

### Командная строка (CLI)

Обработка одного файла:
```bash
rvc-python cli -i input.wav -o output.wav -mp path/to/model.pth -ip path/to/model.index -de cuda:0 -me rmvpe -pi 2
```

Пакетная обработка всей папки:
```bash
rvc-python cli -d ./input_audio -o ./output_audio -mp path/to/model.pth -de cuda:0
```

### Python-библиотека

```python
from rvc_python import RVCInference

rvc = RVCInference(models_dir="rvc_models", device="cuda:0")
print("Доступные модели:", rvc.list_models())

# Можно передать имя папки из models_dir или прямой путь к файлу .pth
rvc.load_model("my_voice")
rvc.set_params(
    f0method="rmvpe",
    f0up_key=0,
    index_rate=0.5,
    filter_radius=3,
    resample_sr=0,
    rms_mix_rate=0.25,
    protect=0.33,
)

# Обрабатываем один файл или папку без повторной загрузки весов
rvc.infer_file("line1.wav", "out1.wav")
rvc.infer_dir("./raw_lines", "./converted_lines")

# Освобождаем видеопамять после работы
rvc.unload_model()
```

### HTTP API

Запуск сервера:
```bash
rvc-python api -p 5050 -l -de cuda:0 -md ./rvc_models -pm my_voice
```

| Метод | Адрес | Что делает |
|---|---|---|
| `GET` | `/health` | Состояние сервера, текущее устройство, точность (`is_half`) и активная модель |
| `GET` | `/models` | Список доступных моделей в `models_dir` |
| `POST` | `/models/{model_name}` | Загрузка модели в память |
| `POST` | `/convert` | Конвертация аудио в base64 (`{"audio_data": "..."}`) → WAV-байты |
| `POST` | `/convert_file` | Конвертация загруженного аудиофайла (`file`) → WAV-байты |
| `GET` | `/params` | Текущие настройки конвертации |
| `POST` | `/params` | Обновление настроек (`{"params": {"f0up_key": 2, "f0method": "rmvpe"}}`) |
| `POST` | `/upload_model` | Загрузка `.zip`-архива с папкой модели в `models_dir` |
| `POST` | `/set_device` | Переключение устройства (`{"device": "cuda:0"}` или `{"device": "cpu"}`) |
| `POST` | `/set_models_dir` | Смена рабочей папки с моделями |

Пример — отправка аудиофайла по HTTP:
```python
import requests

requests.post("http://localhost:5050/models/my_voice")

with open("input.wav", "rb") as f:
    resp = requests.post("http://localhost:5050/convert_file", files={"file": ("input.wav", f)})

resp.raise_for_status()
with open("output.wav", "wb") as out:
    out.write(resp.content)
```

Или через JSON с base64 (`/convert`):
```python
import base64
import requests

with open("input.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

resp = requests.post("http://localhost:5050/convert", json={"audio_data": audio_b64})
resp.raise_for_status()
open("output.wav", "wb").write(resp.content)
```

---

## Структура моделей

По умолчанию библиотека ищет голоса в папке `./rvc_models/`. Для каждой модели создай отдельную подпапку с файлом `.pth` и необязательным `.index`:

```text
rvc_models/
├── narrator/
│   ├── narrator.pth
│   └── added_IVF256_Flat_nprobe_1_narrator_v2.index
└── character_b/
    └── character_b.pth
```

Базовые веса (`hubert_base.pt`, `rmvpe.pt`, `rmvpe.onnx`) автоматически скачиваются при первом запуске с Hugging Face (`Daswer123/RVC_Base`).

---

## Параметры

### Флаги CLI и API

| Флаг | По умолчанию | Назначение |
|---|---|---|
| `-i`, `--input` | — | Входной аудиофайл (режим `cli`) |
| `-d`, `--dir` | — | Папка с аудиофайлами для пакетной обработки (режим `cli`) |
| `-o`, `--output` | `out.wav` | Выходной файл или папка (режим `cli`) |
| `-mp`, `--model` | обязательно в `cli` | Путь к файлу модели `.pth` |
| `-ip`, `--index` | `""` | Путь к файлу `.index` (необязательно) |
| `-md`, `--models_dir` | `rvc_models` | Папка с моделями (режим `api`) |
| `-pm`, `--preload-model` | — | Имя модели для предзагрузки при старте API |
| `-p`, `--port` | `5050` | Порт HTTP-сервера |
| `-l`, `--listen` | `false` | Слушать внешние подключения (`0.0.0.0` вместо `127.0.0.1`) |
| `-de`, `--device` | `cpu:0` | Устройство вычислений: `cpu`, `cuda:0`, `mps` |
| `-v`, `--version` | `v2` | Версия архитектуры модели (`v1` или `v2`) |

### Настройки конвертации голоса

| Флаг / Параметр | По умолчанию (CLI / Python) | За что отвечает |
|---|---|---|
| `-me` / `f0method` | `rmvpe` / `harvest` | Алгоритм извлечения тона: `rmvpe` (лучший баланс), `harvest`, `crepe`, `pm` |
| `-pi` / `f0up_key` | `0` | Сдвиг тона в полутонах (`+12` — на октаву выше, `-12` — ниже) |
| `-ir` / `index_rate` | `0.6` / `0.5` | Сила подмешивания тембра из `.index` (`0.0` – `1.0`) |
| `-fr` / `filter_radius` | `3` | Радиус медианного фильтра для сглаживания тона (`harvest`) |
| `-rsr` / `resample_sr` | `0` | Частота дискретизации на выходе (`0` — родная частота модели, или `>=16000`) |
| `-rmr` / `rms_mix_rate` | `0.25` / `1` | Смешивание огибающей громкости (`0` — исходник, `1` — результат) |
| `-pr` / `protect` | `0.5` / `0.33` | Защита глухих согласных и дыхания (`0.0` – `0.5`) |

---

## Заметки по платформам

- **PyTorch 2.6+:** Чекпоинты (`.pth`, `rmvpe.pt`, `hubert_base.pt`) корректно загружаются при новом дефолте `weights_only=True`, а декоратор `torch.jit.script` безопасно работает на свежих версиях PyTorch.
- **Режим CPU на машине с видеокартой:** Явное указание `-de cpu` или `-de cpu:0` всегда включает `fp32` без падений `batch_norm` на `Half`.
- **macOS (Apple Silicon / MPS):** Переменная `PYTORCH_ENABLE_MPS_FALLBACK=1` включается автоматически при выборе MPS, чтобы неподдерживаемые свёртки `Conv1d` не роняли обработку.
- **История изменений:** см. [GitHub Releases](https://github.com/daswer123/rvc-python/releases).

---

<div align="center">
Лицензия MIT · Автор: <a href="https://github.com/daswer123">daswer123</a>
</div>
