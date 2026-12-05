# Практики курса «Обучение с подкреплением»

Репозиторий практических заданий. Здесь только задания: код, который нужно
дописать, ноутбук с экспериментом и самопроверка. Решений в репозитории нет.

## 1. Окружение

Всё нужное лежит в готовом образе: Python 3.13, numpy, matplotlib, gymnasium,
JupyterLab и TensorBoard, версии зафиксированы в `uv.lock`.

```
ghcr.io/kotovro/rl-course:v0-2027f-v0.1        # linux/amd64 и linux/arm64
```

Запускать из корня репозитория, подключая папку курса внутрь контейнера:

```bash
docker run --rm -it -v "$PWD":/workspace --user "$(id -u):$(id -g)" \
    ghcr.io/kotovro/rl-course:v0-2027f-v0.1 doctor
```

В PowerShell кавычки обязательны: `-v "${PWD}:/workspace"`.

### Задание 0 — диагностика

`doctor` проверяет процессор (AVX/SSE4.2), Python, версии пакетов, GPU, доступ
к сайтам и запись в `runs/`. В конце он печатает блок

```
----- BEGIN RL-COURSE DOCTOR REPORT -----
{ ... }
----- END RL-COURSE DOCTOR REPORT -----
```

Скопируйте его целиком и сдайте — это результат задания 0. Если в итоге
`[FAIL] v0, практики 1–7: НЕ готово`, смотрите, что отмечено красным, и
`docs/troubleshooting.md`.

### Без Docker (uv)

Нужен Python 3.12–3.13 и `uv` ровно той версии, что в образе:

```bash
curl -LsSf https://astral.sh/uv/0.12.8/install.sh | sh   # или: pipx install uv==0.12.8
uv sync --locked
uv run python scripts/doctor.py
```

### JupyterLab

```bash
docker run --rm -it -p 127.0.0.1:8888:8888 -v "$PWD":/workspace \
    --user "$(id -u):$(id -g)" ghcr.io/kotovro/rl-course:v0-2027f-v0.1 \
    jupyter lab --ip=0.0.0.0 --no-browser
```

Открыть `http://127.0.0.1:8888` и скопировать токен из консоли.

## 2. Как проверять себя

У каждой практики есть `check.py` — он проверяет интерфейс и поведение кода,
но не подменяет собой эксперимент:

```bash
docker run --rm -it -v "$PWD":/workspace --user "$(id -u):$(id -g)" \
    ghcr.io/kotovro/rl-course:v0-2027f-v0.1 bash -lc "cd practice01 && python check.py"
```

Без Docker: `uv run python practice01/check.py`.

## 3. Практики

| № | Тема | Папка |
|---|---|---|
| 1 | Многорукие бандиты: ε-жадная стратегия против UCB1 | [practice01/](practice01/) |

Остальные появятся по ходу семестра.

## 4. Как сдавать

Форма сдачи — на усмотрение преподавателя, обычно это:

1. ноутбук с выполненными ячейками и видимым графиком;
2. файл `runs/…` с результатами (папка `runs/` не попадает в git);
3. для задания 0 — блок `BEGIN … END` из `doctor`.

Перед сдачей `check.py` должен заканчиваться на `ГОТОВО`.

## 5. Если что-то не работает

- `docs/troubleshooting.md` — AVX и виртуальные машины, GPU, WSL2, права на файлы.
- `Illegal instruction` при импорте numpy — процессор/ВМ ниже x86-64-v2 (нужен SSE4.2),
  см. troubleshooting.
- «папка курса не подключена» — забыт флаг `-v "$PWD":/workspace`.
- Файлы в `runs/` принадлежат root — добавьте `--user "$(id -u):$(id -g)"`.

## 6. Версии

Версии пакетов зафиксированы в `uv.lock`; образ собран из этих же версий.
`uv sync --locked` ставит ровно их, без обновлений.
