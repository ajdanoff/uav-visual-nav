# UAV Visual Navigation & Geospatial Analytics

[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![Tests](https://img.shields.io/badge/tests-pytest-informational)

Модульный движок компьютерного зрения, проективной геометрии и геопространственной
аналитики для визуальной локализации БВС при подавлении GNSS.

Основные возможности:

- перевод косого кадра камеры в North-up виртуальный надир;
- обратная проекция пикселей на плоскость земли в локальные ENU-метры;
- визуальная привязка к геопривязанному ортофотоплану;
- слияние дрейфующей VIO-одометрии с редкими map-matching коррекциями;
- проверка траектории и целей относительно No-Fly Zone с учётом неопределённости.

## Архитектура

```mermaid
flowchart LR
    CAM[Камера БВС] --> CG[camera_geometry]
    CG --> BEV[Виртуальный надир]
    BEV --> MM[map_matcher]
    ORTHO[Ортофотоплан] --> MM
    VIO[VIO-одометрия] --> EKF[ekf_fusion]
    MM --> EKF
    EKF --> NAV[Оценка положения ENU]
    NAV --> GF[geofence]
    NFZ[No-Fly Zones] --> GF
```

| Модуль | Назначение |
|---|---|
| `camera_geometry.py` | Модель камеры, поворот gimbal → ENU, ray-ground intersection, BEV |
| `map_matcher.py` | Поиск по ортофотоплану, ORB/AKAZE/ONNX, MAGSAC++ |
| `ekf_fusion.py` | 4-state линейный KF: положение и скорость в ENU |
| `geofence.py` | Shapely + pyproj: NFZ, буферы неопределённости, overlap |
| `demo.py` | Синтетический 45-секундный пролёт без GNSS |

## Требования

- Python 3.10 или новее.
- `opencv-python`, `numpy`, `shapely`, `pyproj`, `matplotlib`.
- На Linux для `opencv-python` может понадобиться системная библиотека `libGL`:

```bash
sudo apt-get update
sudo apt-get install -y libgl1 libglib2.0-0
```

Либо используйте `opencv-python-headless`, если графика не нужна.

## Быстрый старт

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"

pytest -v --strict-markers
python demo.py
```

Диагностический график сохраняется в:

```text
docs/assets/gnss_denied_nav_demo.png
```

## Тесты

Только быстрые unit-тесты:

```bash
pytest -v -m "not integration"
```

Все тесты, включая синтетический прогон мап-матчинга:

```bash
pytest -v --strict-markers
```

## Соглашения

- Мировая система: локальные ENU-метры, `X` — East, `Y` — North, `Z` — Up.
- Камера: `X` — right, `Y` — down, `Z` — optical axis.
- `CameraPose::R` переводит координаты камеры в ENU.
- Земля предполагается плоской: `Z = 0`.
- Ортофотоплан ориентирован на север, `+X` — East, `+Y` — South.
- Надир-патч предварительно приведён к GSD ортофотоплана.

## Ограничения MVP

- EKF оценивает только `[east, north, vel_east, vel_north]`.
- Ориентация БВС не оценивается и предполагается известной из IMU/gimbal.
- `camera_geometry` не моделирует рельеф: используется плоскость `Z = 0`.
- Геозоны по умолчанию двумерные; высотные границы `min_alt_m/max_alt_m` опциональны.
- Мап-матчинг предполагает North-up ортофотоплан и примерно постоянный GSD.
- ONNX-бэкенд ожидает модель, уже выполняющую NMS и возвращающую готовые
  keypoints/descriptors.

## Структура проекта

```text
src/uav_visual_nav/
  camera_geometry.py
  map_matcher.py
  ekf_fusion.py
  geofence.py

tests/
  test_geometry_and_geofence.py
  test_matcher_and_ekf.py

demo.py
pyproject.toml
.github/workflows/ci.yml
```