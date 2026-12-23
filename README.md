# asr-api

Сервер распознавания речи с OpenAI-совместимым HTTP API. Один процесс обслуживает
одну модель. Для параллельного запуска [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[GigaAM v3 и v4](https://github.com/salute-developers/GigaAM) используйте отдельные контейнеры.

| Модель | Тег NVIDIA | Тег CPU | Порт в Compose | Возможности |
| --- | --- | --- | --- | --- |
| `large-v3-turbo` | `whisper` | `whisper-cpu` | 3373 | Много языков, подсказки, определение языка |
| `v3_e2e_rnnt` | `gigaam-v3` | `gigaam-v3-cpu` | 3375 | Русский |
| `v4_rnnt` | `gigaam-v4` | `gigaam-v4-cpu` | 3376 | Русский и английский в одной записи |

Образы публикуются в `ghcr.io/the80hz/asr-api`. Для развёртывания закрепите
тег на конкретном коммите по шаблону `<тег>-sha-<короткий SHA>`.
GigaAM с CUDA собирается для `linux/amd64`, остальные варианты также для `linux/arm64`.

Все три модели поддерживают `/transcribe`, `/v1/audio/transcriptions`, форматы
`json`, `text`, `srt`, `vtt`, `verbose_json`, временные метки слов и раздельное
распознавание каналов. Сервер загружает модель при старте и повторно по первому
запросу после выгрузки. При нехватке видеопамяти возможен переход на CPU.
[Замеры и решения](docs/README.md).

## Быстрый старт

### Docker Compose

Нужны Docker Compose 2.24 или новее и для GPU — NVIDIA Container Toolkit.
Настройки можно скопировать из [sample.env](sample.env) в `.env`.
Без профилей Compose запускает Whisper. Чтобы запустить только один сервис,
укажите его имя. Для локальной сборки добавьте `--build` после `up`.

```bash
docker compose up -d
docker compose up -d gigaam-v4
docker compose --profile gigaam-v3 --profile gigaam-v4 up -d
docker compose -f compose.yml -f compose.gpu.yml --profile gigaam-v3 --profile gigaam-v4 up -d
```

Первая команда запускает Whisper на CPU, вторая выбирает только GigaAM v4.
Третья поднимает все три сервиса на CPU, четвёртая — на GPU. У каждого сервиса
свои тома весов и логов. Порты задают `PORT`, `GIGAAM_V3_PORT`, `GIGAAM_V4_PORT`.
Для v3 также работают прежние `GIGAAM_PORT` и профиль `gigaam`.

### Docker без Compose

Внутри отдельного контейнера по умолчанию используется порт 3373.
Выбор `--target` совпадает с тегом. Без него собирается `whisper-cpu`.

```bash
docker build --target gigaam-v4-cpu -t asr-api:gigaam-v4-cpu .
docker run --rm -p 127.0.0.1:3376:3373 \
  -v asr_api_gigaam_v4_cache:/home/asr/.cache/gigaam asr-api:gigaam-v4-cpu
```

Для готового GPU-образа после публикации в GHCR достаточно одной команды.

```bash
docker run --rm --gpus all -p 127.0.0.1:3376:3373 \
  -v asr_api_gigaam_v4_cache:/home/asr/.cache/gigaam ghcr.io/the80hz/asr-api:gigaam-v4
```

### Переход с whisper-server

- Смените путь образа с `ghcr.io/the80hz/whisper-api` на `ghcr.io/the80hz/asr-api`.
  Старым тегам `latest`, `gpu`, `gigaam`, `gigaam-cpu` соответствуют
  `whisper-cpu`, `whisper`, `gigaam-v3`, `gigaam-v3-cpu`. Для сборки используйте
  `--target` с новым тегом вместо `--build-arg VARIANT`.
- При `docker run --env-file` удалите из общего файла `ENGINE` и `GIGAAM_MODEL`,
  иначе они заменят выбор образа. В Compose приоритет у настроек конкретного сервиса.
  Для смены весов в нём предусмотрены `GIGAAM_V3_MODEL` и `GIGAAM_V4_MODEL`.
- Контейнеры работают с UID и GID 1000. При подключении каталогов хоста проверьте
  доступ на запись. Логи пишутся в `/app/logs`, кеши — в `/home/asr/.cache/huggingface`
  и `/home/asr/.cache/gigaam`. Чтобы подключить старые каталоги в Compose, задайте
  `WHISPER_CACHE_DIR=./model-cache`, `WHISPER_LOG_DIR=./logs`,
  `GIGAAM_V3_CACHE_DIR=./model-cache/gigaam` и `GIGAAM_V3_LOG_DIR=./logs/gigaam`.
  Для v4 есть отдельные `GIGAAM_V4_CACHE_DIR` и `GIGAAM_V4_LOG_DIR`.
- Команда запуска теперь `asr-api`, приложение для Uvicorn — `asr_api.server:app`.
  Адреса HTTP API сохранены.

### uv

Для локального запуска нужны Python 3.13 и [uv](https://docs.astral.sh/uv/).
Выберите одну из команд. Для NVIDIA у Whisper добавьте `--extra gpu`,
у GigaAM замените `--extra gigaam-cpu` на `--extra gigaam`.

```bash
uv run --locked asr-api
ENGINE=gigaam GIGAAM_MODEL=v3_e2e_rnnt PORT=3375 uv run --locked --extra gigaam-cpu asr-api
ENGINE=gigaam GIGAAM_MODEL=v4_rnnt PORT=3376 uv run --locked --extra gigaam-cpu asr-api
```

При первом старте сервис скачивает веса в `~/.cache/huggingface` или
`~/.cache/gigaam`. До завершения загрузки HTTP недоступен.

### Проверка

Для GigaAM v4 проверьте `model=v4_rnnt` и `model_state=loaded`, затем
отправьте короткую запись с речью. Проба тишины в `/health` проверяет детектор
речи, но может завершиться до вызова декодера.

```bash
curl -fsS localhost:3376/health
curl -fsS localhost:3376/v1/audio/transcriptions \
  -F file=@audio.wav -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

## API

### `POST /v1/audio/transcriptions`

Поля `multipart/form-data` в духе OpenAI:

| Поле | Смысл |
| --- | --- |
| `file` | аудио или видео |
| `model` | принимается для совместимости; работает модель из настроек |
| `language` | код языка, например `ru` или `en` |
| `prompt` | начальная подсказка |
| `hotwords` | термины через запятую или с новой строки (имена, препараты, услуги), уходят в `hotwords` faster-whisper |
| `channels` | `mix` (по умолчанию) или `split`, см. [Длинные записи и стерео](#длинные-записи-и-стерео) |
| `timestamp_granularities[]` | `word` — слова внутри каждого сегмента |
| `response_format` | `json`, `text`, `srt`, `vtt`, `verbose_json` |
| `temperature` | температура декодирования, по умолчанию `0` |
| `timeout_seconds` | таймаут этого запроса на стороне сервера |

`/v1/audio/translations` устроен так же (без `hotwords`, `channels` и
`timestamp_granularities[]`) и переводит на английский задачей Whisper
`translate`.

Ответ `verbose_json`:

```json
{"task": "transcribe", "language": "ru", "duration": 123.4, "text": "...",
 "model": "large-v3-turbo", "channels": 2, "channel_mode": "split",
 "segments": [{"id": 0, "start": 0.0, "end": 2.1, "text": "...", "avg_logprob": -0.2,
               "compression_ratio": 1.1, "no_speech_prob": 0.01, "channel": 0,
               "words": [{"start": 0.0, "end": 0.4, "word": "...", "probability": 0.9}]}],
 "words": [{"start": 0.0, "end": 0.4, "word": "...", "probability": 0.9}]}
```

- `model` — модель, которая реально работала. При переходе на CPU Whisper
  может сменить модель на `CPU_FALLBACK_MODEL`. GigaAM сохраняет выбранную версию.
- `channels` — число каналов файла, `channel_mode` повторяет запрос; `channel`
  есть у каждого сегмента при `split`.
- `words` внутри сегментов только с `timestamp_granularities[]=word`. Общий список
  `words` наверху ответа остаётся для совместимости и есть в любом `verbose_json`.

### `POST /transcribe`

Поле `file` и параметры запроса `task` (`transcribe` или `translate`),
`language`, `word_timestamps`, `timeout_seconds`. В ответе `text` на верхнем
уровне. Этим путём пользуется удалённый STT-клиент бота: Telegram `voice.ogg`
в `file`, `?language=ru`.

### `GET /health`

Состояние сервиса и модели. Спящую модель не будит, `?wake=true` будит
принудительно.

| Поле | Смысл |
| --- | --- |
| `model_state` | `loaded` или `sleeping` |
| `engine`, `model` | движок и имя весов, например `gigaam` и `v4_rnnt` |
| `device`, `compute_type` | устройство и тип вычислений последней загрузки. У GigaAM это тип энкодера, `float16` на CUDA и `float32` на CPU |
| `cpu_fallback` | `true`, если модель на CPU после нехватки видеопамяти |
| `model_idle_seconds`, `model_unload_seconds` | сколько осталось до выгрузки |
| `transcribe_workers` | сколько записей обрабатывается одновременно |

Если задан `API_TOKEN`, пути распознавания требуют
`Authorization: Bearer <токен>`; `/health` открыт.

## Длинные записи и стерео

faster-whisper сам режет звук на окна по 30 с, поэтому двухчасовой файл не нужно
делить вручную. Ограничения:

- **Загрузка.** Тело запроса пишется на диск, не в память. Запрос с
  `Content-Length` больше `MAX_UPLOAD_MB` получает 413 до приёма тела; размер
  проверяется ещё раз при копировании. Временного места нужно примерно вдвое
  больше размера файла.
- **Длительность.** Запись длиннее `MAX_AUDIO_SECONDS` получает 413.
- **Таймаут.** Ожидание результата —
  `max(DEFAULT_TIMEOUT_SECONDS, длительность * TIMEOUT_PER_AUDIO_SECOND)`, время в
  очереди входит. Явный `timeout_seconds` важнее. Если длительность не прочиталась
  из заголовка, действует `DEFAULT_TIMEOUT_SECONDS`. По таймауту клиент получает
  504, а запись, которая ещё ждала в очереди, уже не распознаётся.
- **Непригодный файл.** Повреждённый файл, не аудио или видео без звуковой дорожки
  получает 400.
- **Память.** Файл декодируется целиком в 16 кГц float32: около 460 МБ на 2 часа
  моно. `channels=split` держит все каналы сразу, двухчасовое стерео — около 1 ГБ.

`channels=split` распознаёт каналы стерео по отдельности, и говорящий известен по
каналу без диаризации:

- у каждого сегмента есть `channel` (с нуля), сегменты всех каналов слиты в один
  список по `start`, `id` — позиция в нём;
- моно — это один канал (`channel: 0`), а не ошибка; файл с тремя и больше
  каналами делится на столько же прогонов;
- без `language` Whisper определяет язык по каналу 0 и использует его для остальных;
- каналы идут по очереди, так что `split` занимает примерно суммарную длительность
  каналов.

Реальный двухчасовой файл на 500 МБ на GPU не проверялся.

## GigaAM

`ENGINE=gigaam` поддерживает обе версии. Без указания модели сохраняется
`v3_e2e_rnnt`. Для v4 используйте `v4_rnnt`. В v4 сервис запускает только
декодер `e2e`, который возвращает оформленный текст с пунктуацией и цифрами.
Обработка файлов остаётся пакетной. Потокового HTTP API нет.

Отличия:

- Для обеих версий Silero VAD ищет речь. Сервер режет запись по паузам на части
  до 24 с, обрабатывает их пачками (`GIGAAM_BATCH_SIZE`) и разбивает результат
  на фразы по паузам между словами.
- Детектор речи смотрит на запись дважды: как есть и выровненной по громкости
  (`GIGAAM_QUIET_SPEECH`). Из второго прохода берутся только слова там, где первый
  видел тишину. Так не пропадает тихий голос после громкого звука; цена — примерно
  вдвое больше работы модели.
- Параметры `hotwords`, `prompt`, `temperature` и `language` игнорируются.
  За переводом обращайтесь к Whisper. Оба варианта GigaAM даже на запрос
  перевода вернут расшифровку на исходном языке.
- В ответах `verbose_json` и `/transcribe` поле `language` у v3 равно `"ru"`.
  v4 понимает русскую и английскую речь, но не определяет язык записи
  отдельным полем, поэтому возвращается `null`.
- У слов нет `probability`, у сегментов нет `avg_logprob`.
- Тире диалога, которое модель пишет отдельным токеном, отбрасывается.
- При нехватке видеопамяти та же модель перегружается на CPU, меньшей нет.
- На GPU модель прогревается сразу после загрузки, поэтому первый запрос не ждёт
  подготовки CUDA. Загрузка из-за этого длиннее примерно на 2 с.
- На CPU модель считает в `CPU_THREADS` потоков. Детектор речи всегда работает в
  одном: с несколькими он становится медленнее.

Декодирование — цикл на Python, поэтому больше нескольких `TRANSCRIBE_WORKERS`
потоки ждут друг друга. Для большей пропускной способности — несколько
контейнеров или `uvicorn --workers N`.

## Засыпание модели и переход на CPU

Модель не держится в памяти между запросами: после `MODEL_UNLOAD_SECONDS` простоя
она выгружается и освобождает видеопамять, следующий запрос грузит её заново. На
общей карте это даёт соседям пользоваться ей, пока распознавать нечего.

Пробуждение может попасть на момент, когда карту занял кто-то другой. При
`CUDA_OOM_FALLBACK_CPU=true` нехватка видеопамяти не роняет запрос: модель
грузится на CPU, распознавание продолжается. CTranslate2 выделяет память лениво,
поэтому перехват работает и при загрузке, и посреди распознавания. Переход
действует на одну загрузку, следующее пробуждение снова пробует GPU. При
`MODEL_UNLOAD_SECONDS=0` модель не засыпает, поэтому сервис сам раз в 5 минут
пробует вернуть её на GPU. До этого запросы обслуживает модель на CPU.

Запуск на CPU — это не GPU с другим флагом:

- **Модель.** `WHISPER_MODEL` подобрана под GPU, на CPU она слишком медленная.
  Переход грузит `CPU_FALLBACK_MODEL` (`small`), если она не пуста.
- **Тип вычислений.** GPU-типов `int8_float16` и `float16` у CTranslate2 на CPU
  нет. Любой запуск на CPU берёт `CPU_FALLBACK_COMPUTE_TYPE` и при необходимости
  понижает его до поддерживаемого. Это касается и явного `DEVICE=cpu`, и
  `DEVICE=auto` без GPU; модель в этих случаях остаётся `WHISPER_MODEL`.

Замеры, по которым выбраны значения: [docs/research.md](docs/research.md).

## Параллельная обработка

По умолчанию записи обрабатываются по одной. `TRANSCRIBE_WORKERS=N` даёт N
записям идти одновременно на одной загруженной модели, остальные ждут в очереди
(`QUEUE_MAX_SIZE`). Каждая запись в работе занимает свою долю видеопамяти и ядро
CPU на декодирование звука, поэтому число поднимают на простаивающей карте, а не
на занятой.

## Настройки

Переменные окружения, образец — [sample.env](sample.env).

| Переменная | По умолчанию | Смысл |
| --- | --- | --- |
| `PORT` | `3373` | порт HTTP |
| `ENGINE` | `whisper` | `whisper` или `gigaam` |
| `WHISPER_MODEL` | `large-v3-turbo` | модель faster-whisper |
| `GIGAAM_MODEL` | `v3_e2e_rnnt` | веса GigaAM. В образах v4 установлено `v4_rnnt` |
| `GIGAAM_DOWNLOAD_ROOT` | пусто | каталог весов GigaAM; пусто — `~/.cache/gigaam` |
| `GIGAAM_BATCH_SIZE` | `16` | кусков одной записи в одной пачке GigaAM |
| `GIGAAM_QUIET_SPEECH` | `true` | второй проход детектора по выровненной громкости |
| `GIGAAM_SHORT_WAV` | `false` | для `v4_rnnt` ускоряет короткие WAV всех клиентов этого экземпляра. Только стандартный заголовок 44 байта, PCM16 mono 16 кГц до 35 с в режиме `mix`. Читает PCM напрямую, использует Silero Sequence из silero-vad 6.2.3 и повторно использует результат GigaAM при совпадении границ обоих проходов. Другие форматы идут обычным путём |
| `GIGAAM_SHORT_WAV_PACK` | `false` | при включённом `GIGAAM_SHORT_WAV` и `GIGAAM_BATCH_SIZE` от 2 объединяет в одну пачку два разных фрагмента одной короткой записи до 12 с. Изменение размера пачки может повлиять на распознанный текст и метки времени |
| `DEVICE` | `auto` | `auto`, `cpu` или `cuda` |
| `COMPUTE_TYPE` | `int8` | тип вычислений faster-whisper: `int8`, `int8_float16`, `float16` |
| `CPU_THREADS` | `0` | потоки CPU для faster-whisper и для GigaAM на CPU; `0` — выбор библиотеки. В контейнере с ограничением по CPU задайте число явно: библиотека видит все ядра хоста |
| `QUEUE_MAX_SIZE` | `8` | ожидающих задач, дальше 429 |
| `TRANSCRIBE_WORKERS` | `1` | записей одновременно |
| `DEFAULT_TIMEOUT_SECONDS` | `180` | минимальный таймаут запроса |
| `TIMEOUT_PER_AUDIO_SECOND` | `1.0` | таймаут на секунду аудио |
| `MAX_UPLOAD_MB` | `500` | предел размера файла |
| `MAX_AUDIO_SECONDS` | `7500` | предел длительности записи |
| `MODEL_UNLOAD_SECONDS` | `60` | выгрузка после простоя; `0` — не выгружать |
| `HEALTH_WAKE_MODEL` | `false` | разрешить `/health` будить модель |
| `CUDA_OOM_FALLBACK_CPU` | `true` | переход на CPU при нехватке видеопамяти |
| `CPU_FALLBACK_MODEL` | `small` | модель для этого перехода; пусто — `WHISPER_MODEL` |
| `CPU_FALLBACK_COMPUTE_TYPE` | `int8` | тип вычислений на CPU |
| `VAD_FILTER` | `true` | VAD faster-whisper перед распознаванием |
| `VAD_THRESHOLD` | `0.5` | порог вероятности речи Silero VAD |
| `VAD_MIN_SILENCE_DURATION_MS` | `500` | тишина, которая разделяет фрагменты речи |
| `VAD_SPEECH_PAD_MS` | `200` | запас вокруг найденной речи |
| `CONDITION_ON_PREVIOUS_TEXT` | `false` | подавать предыдущее окно в следующее; выключено против зацикливания |
| `REPETITION_PENALTY` | `1.1` | штраф за уже сгенерированные токены |
| `NO_REPEAT_NGRAM_SIZE` | `3` | запрет повторов n-грамм этой длины; `0` — без запрета |
| `COMPRESSION_RATIO_THRESHOLD` | `2.2` | слишком сжимаемый (повторяющийся) текст считается неудачей |
| `LOG_PROB_THRESHOLD` | `-1.0` | повтор декодирования при низкой средней вероятности |
| `NO_SPEECH_THRESHOLD` | `0.6` | порог «окно — тишина» |
| `TEMPERATURE_FALLBACK` | `true` | повтор с повышенной температурой при провале порогов |
| `HALLUCINATION_SILENCE_THRESHOLD` | `1.0` | пропуск тишины вокруг подозрительных галлюцинаций; `0` — выключить |
| `LOG_LEVEL` | `INFO` | уровень логов |
| `LOG_FILE` | `logs/asr.log` | файл логов, каталог создаётся сам |
| `API_TOKEN` | пусто | bearer-токен для путей распознавания |
| `API_KEY` | пусто | старое имя `API_TOKEN` для совместимости; `API_TOKEN` важнее |

## Структура

```text
src/asr_api/
├── server.py          API, очередь, жизненный цикл модели, faster-whisper
├── gigaam_engine.py   движок GigaAM: VAD-нарезка, пачки, второй проход
├── chunking.py        нарезка записи на куски по паузам
├── audio.py           чтение и декодирование аудио
└── config.py          настройки из окружения
scripts/               замеры скорости на CPU и GPU
docs/                  история, решения и замеры
```

## Разработка

```bash
uv sync --locked
make check
```

`make check` запускает Ruff, Pyright и pytest. В [CI](.github/workflows/docker-publish.yml)
дополнительно проверяется выбор моделей в Compose. На pull request собираются
все шесть образов. При push в `main` они публикуются в GHCR.
