# Troubleshooting

## Что требуется от процессора

| Что | Требование | Что будет без него |
|---|---|---|
| v0: NumPy ≥ 2.4 | **x86-64-v2** (SSE4.2, POPCNT): Intel примерно с 2008 года, AMD — с 2011 | `Illegal instruction` уже при `import numpy` |
| PyTorch | работает и без AVX | медленнее (`cpu_capability = DEFAULT`) |
| MuJoCo (практики 9+) | **AVX** | `Illegal instruction` при импорте |
| JAX | **AVX** | `RuntimeError: ... built using AVX instructions` |
| Apple Silicon, ARM | ничего из этого не нужно | — |

Проверка в Linux:

```bash
grep -o -w -E 'avx|avx2|sse4_2|hypervisor' /proc/cpuinfo | sort -u
```

Есть `hypervisor`, но нет `avx` — почти наверняка AVX у железа есть, но его скрывает
гипервизор. Docker ничего не эмулирует: контейнер видит ровно тот процессор, что и ВМ.

## AVX

### VirtualBox на Windows

Если в Windows включён Hyper-V (его включают WSL2, Docker Desktop, «Песочница», а также
«Изоляция ядра → Целостность памяти»), VirtualBox работает не сам, а через Windows
Hypervisor Platform. В этом режиме гостю не видны AVX/AVX2. Признак — в `VBox.log` есть
строки с `NEM:`.

Варианты, по убыванию рекомендации:

1. **Не использовать VirtualBox.** Взять WSL2 — он на Hyper-V и видит AVX. Или ВМ в самом
   Hyper-V.
2. Отключить гипервизор Windows: `bcdedit /set hypervisorlaunchtype off`, выключить
   «Целостность памяти», перезагрузиться. **Цена:** перестанут работать WSL2 и Docker Desktop.
   Бывает, что и после этого AVX не появляется.

### Proxmox / QEMU / KVM / virt-manager

Тип процессора по умолчанию (`kvm64`, `qemu64`) — это x86-64-v1: без AVX и **без SSE4.2**,
то есть не работает даже v0.

- Proxmox: VM → Hardware → Processors → Type: `host` (или хотя бы `x86-64-v3`).
- libvirt: `<cpu mode='host-passthrough'/>`; в virt-manager — «Copy host CPU configuration».
- QEMU: `-cpu host`.

### VMware

Если Hyper-V в Windows включён, VMware Workstation работает поверх него. Пропадает ли при
этом AVX у гостя — **не проверено**, нужен тест (`doctor.py` покажет).

## GPU в виртуальной машине

- **WSL2** — рабочий путь для CUDA на Windows: GPU пробрасывается паравиртуализацией
  (`/dev/dxg`). Драйвер NVIDIA ставится только в Windows.
- **VMware Workstation / Player** — PCI passthrough нет. Гость видит только виртуальный
  адаптер «VMware SVGA», CUDA недоступна.
- **ESXi** — DirectPath I/O: карта целиком отдаётся одной ВМ. Хосту нужна другая
  видеокарта. С драйвера R465 NVIDIA официально допускает passthrough GeForce, но
  официально — только для гостевой Windows 10.
- **Proxmox / KVM** — VFIO passthrough: работает, но настройка не для студентов.

## Docker и GPU

- Linux: драйвер NVIDIA + NVIDIA Container Toolkit, запуск с `--gpus all`.
- Windows: Docker Desktop (WSL2 backend) + драйвер NVIDIA для Windows, запуск с `--gpus all`.
- macOS: GPU в Docker недоступна. Для MPS нужна нативная установка через `uv`.
- PyTorch из PyPI сейчас собран под CUDA 13: драйвер NVIDIA нужен ветки 580 или новее.

## WSL2

- Репозиторий держите внутри WSL (`~/rl-course`). Папки `/mnt/c/...` работают через 9p —
  медленно. `doctor.py` об этом предупредит.

## Права на файлы (Linux)

- Запускайте контейнер с `--user "$(id -u):$(id -g)"`. Иначе файлы в `runs/` на хосте
  могут оказаться чужими.
- Данные в контейнере пропадают не при остановке, а при удалении контейнера (`--rm` удаляет
  сразу). Всё, что нужно сохранить, пишите в `runs/`: это папка с хоста.

## macOS

- `Illegal instruction` на Mac с Apple Silicon почти всегда означает, что запущен x86-Python
  через Rosetta. Поставьте Python для arm64 (`uv` делает это сам).
