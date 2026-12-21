# edge_cv_runtime

On-device CV runtime: camera input, ONNX / OpenVINO / TensorRT inference, and p50/p95 latency benchmarks.

Репозиторий: [github.com/vadimdddd/edge_cv_runtime](https://github.com/vadimdddd/edge_cv_runtime)

Контур на краю: кадр с камеры, файла или синтетики → letterbox → инференс → YOLOX decode/NMS → решение OK/NG → таблица задержек. Один и тот же ONNX гоняется через ONNX Runtime, OpenVINO и TensorRT. Если бэкенд на машине недоступен, `bench` его пропускает и пишет причину.

## Возможности

- Источники: `camera`, `video`, `image`, `synthetic`
- Бэкенды: `ort`, `openvino`, `tensorrt`
- Модель по умолчанию: YOLOX-Nano ONNX, Apache 2.0, вход `1x3x416x416`
- Метрики: p50 / p95 / p99, mean, FPS, dropped frames
- Стадии: capture, preprocess, infer, postprocess, e2e
- CLI: `probe`, `run`, `bench`
- Аннотированный первый кадр пишется в `out/`

## Структура

```text
assets/sample.jpg             CC0 sample-кадр для run/bench
examples/                     аннотированные кадры ORT и OpenVINO
configs/default.yaml          модель, источник, пороги, список бэкендов
scripts/fetch_assets.py       скачивает YOLOX-Nano и при необходимости sample.jpg
src/edge_cv_runtime/
  capture.py                  камера / видео / картинка / синтетика
  preprocess.py               letterbox
  backends/                   ORT, OpenVINO, TensorRT
  postprocess.py              decode + NMS
  decision.py                 OK/NG по reject_classes
  pipeline.py                 цикл и таймеры
  metrics.py                  перцентили
  probe.py                    железо и доступность бэкендов
  cli.py                      команды
tests/                        unit + smoke при наличии модели
docker/Dockerfile             CPU-образ
```

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -r requirements-openvino.txt
pip install -e .
python scripts/fetch_assets.py
```

На Linux/macOS активация: `source .venv/bin/activate`.

TensorRT ставится отдельно на машине с поддерживаемой NVIDIA GPU. На GeForce GT 730 и других Fermi/Kepler картах современный TensorRT не работает: бэкенд остаётся в коде и пропускается в `bench`.

## Команды

Проверка хоста:

```bash
python -m edge_cv_runtime probe
```

Прогон на sample-изображении:

```bash
python -m edge_cv_runtime run --source image --path assets/sample.jpg --backend ort --frames 30
```

Камера:

```bash
python -m edge_cv_runtime run --source camera --camera-index 0 --backend openvino --frames 100
```

Сравнение бэкендов:

```bash
python -m edge_cv_runtime bench --source image --path assets/sample.jpg --frames 100
```

Если камера не открывается, runtime завершается с явной ошибкой. Для проверки без камеры используйте `--source image` или `--source synthetic`.

## Пример

Исходный кадр: `assets/sample.jpg`. YOLOX-Nano находит класс `cat` со score 0.81. Рамка и решение OK рисуются поверх кадра.

Исходный кадр:

![Серый кот на пне, исходный кадр](assets/sample.jpg)

ONNX Runtime:

![Детекция cat на бэкенде ORT](examples/ort_cat.jpg)

OpenVINO:

![Детекция cat на бэкенде OpenVINO](examples/openvino_cat.jpg)

Фото: Grey Domestic Cat, автор gayulo, источник [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Grey_Domestic_Cat.jpg) / Pixabay, лицензия CC0. Аннотированные кадры получены командой `run` на этом репозитории.

## Как читать bench

`p50_ms` — типичная задержка кадра. `p95_ms` — хвост, по нему смотрят бюджет линии или робота. FPS считается как `1000 / mean_ms` по выбранной стадии. В таблице по умолчанию стадия `e2e`: preprocess + infer + postprocess + annotate. Стадия `capture` пишется отдельно; `loop` = capture + e2e.

Цифры имеют смысл только вместе с железом. Их печатает `probe`: CPU, GPU, версия драйвера, доступные устройства OpenVINO.

## Измерение 2026-12-21

Хост: Windows 11, Intel Core i3-10105F, 8 GB RAM, Python 3.14.3. OpenVINO 2026.5.1, устройство только `CPU` (у процессора нет iGPU). GPU: GeForce GT 730, драйвер 456.71, CUDA 11.1. Камера HP USB Webcam в системе есть, OpenCV её не открыл.

Модель YOLOX-Nano, источник `assets/sample.jpg`, 80 кадров после 10 warmup, annotate включён.

| backend | e2e p50, ms | e2e p95, ms | infer p50, ms | e2e FPS |
| --- | ---: | ---: | ---: | ---: |
| OpenVINO CPU | 14.95 | 20.39 | 9.40 | 65.78 |
| ONNX Runtime CPU | 18.00 | 24.99 | 11.62 | 52.79 |
| TensorRT | skipped | skipped | skipped | skipped |

TensorRT пропущен: пакет не установлен, а GT 730 современный TensorRT не поддерживает. На этой машине сравнивать можно ORT и OpenVINO. Цифры с Jetson сюда не переносятся.

## Ограничения

- Сейчас один семейный декодер: YOLOX. Другая модель потребует свой preprocess/postprocess.
- OpenCV VideoCapture на Windows зависит от драйвера камеры и прав конфиденциальности.
- TensorRT собирает `.engine` под конкретную GPU и версию TensorRT. Engine нельзя переносить на другую архитектуру.
- OpenVINO на CPU работает и без Intel iGPU. iGPU/NPU подключаются через `--device GPU` или другое имя из `probe`.
- Это runtime и стенд измерений, не готовая система контроля качества.

## Тесты

```bash
python -m pytest tests -q
```

## Лицензия

Код репозитория: MIT. YOLOX-Nano: Apache 2.0, Megvii. `assets/sample.jpg`: CC0, gayulo / Pixabay, Wikimedia Commons.
