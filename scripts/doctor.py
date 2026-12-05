#!/usr/bin/env python3
"""Диагностика окружения курса RL («Задание 0»).

Запуск:
    python scripts/doctor.py            # полный отчёт
    python scripts/doctor.py --offline  # без проверки доступа к сайтам

Скрипт использует только стандартную библиотеку и совместим с Python >= 3.8,
поэтому его можно запустить системным Python ещё ДО установки окружения.

Все проверки, которые грузят нативный код (numpy, torch, MuJoCo, JAX, драйвер
CUDA), идут в отдельных процессах: если библиотека падает с «Illegal
instruction» (нет AVX), это фиксируется в отчёте, а сам скрипт продолжает работу.

Код выхода: 0 — окружение v0 (практики 1–7) готово, 1 — нет.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import re
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

DOCTOR_VERSION = "0.2.0"
ROOT = Path(__file__).resolve().parent.parent
TROUBLESHOOTING = "docs/troubleshooting.md"

OK, WARN, FAIL, NA = "ok", "warn", "fail", "na"
ICONS = {OK: "🟢", WARN: "🟡", FAIL: "🔴", NA: "⚪"}
ASCII_ICONS = {OK: "[OK]  ", WARN: "[WARN]", FAIL: "[FAIL]", NA: "[ -- ]"}

WINDOWS_ILLEGAL_INSTRUCTION = 0xC000001D

# Только для тестов инфраструктуры: префикс команды для проб, например
#   RL_DOCTOR_PROBE_PREFIX="qemu-x86_64-static -cpu Nehalem"
# — так пробы выполняются на эмулированном процессоре без AVX.
import shlex  # noqa: E402

PROBE_PREFIX = shlex.split(os.environ.get("RL_DOCTOR_PROBE_PREFIX", ""))


# --------------------------------------------------------------------------- #
# Вспомогательное
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self, ascii_only: bool):
        self.items = []
        self.facts = {}
        self.icons = ASCII_ICONS if ascii_only else ICONS
        self.section = ""

    def start(self, title: str) -> None:
        self.section = title
        print("\n" + title)
        print("-" * len(title))

    def add(self, key: str, status: str, msg: str, hint: str = "") -> None:
        self.items.append(
            {"section": self.section, "key": key, "status": status, "msg": msg, "hint": hint}
        )
        print(f"{self.icons[status]} {key}: {msg}")
        if hint:
            for line in textwrap.wrap(hint, 88):
                print(f"      {line}")


def read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def describe_returncode(rc: int) -> str:
    if rc < 0:
        try:
            name = signal.Signals(-rc).name
        except (ValueError, AttributeError):
            name = f"signal {-rc}"
        if name == "SIGILL":
            return "SIGILL (Illegal instruction): процессор не поддерживает нужные инструкции (AVX или SSE4.2)"
        if name == "SIGKILL":
            return "SIGKILL: процесс убит, часто из-за нехватки памяти"
        return name
    if os.name == "nt" and (rc & 0xFFFFFFFF) == WINDOWS_ILLEGAL_INSTRUCTION:
        return "STATUS_ILLEGAL_INSTRUCTION: процессор не поддерживает нужные инструкции (AVX или SSE4.2)"
    return f"код выхода {rc}"


# Узнаваемые сообщения об ошибках: (фрагмент вывода, что он значит).
KNOWN_ERRORS = [
    ("built using AVX instructions", "библиотека собрана с AVX, а процессор (или ВМ) его не даёт"),
    ("No module named", "модуль не найден: окружение установлено не полностью"),
    ("MemoryError", "не хватило памяти"),
]


def run_probe(code: str, timeout: int) -> dict:
    """Выполнить фрагмент кода в отдельном интерпретаторе; он печатает JSON в последней строке."""
    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    env.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    env.setdefault("JAX_PLATFORMS", "")  # пусть JAX сам выберет устройство
    try:
        p = subprocess.run(
            PROBE_PREFIX + [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=str(ROOT),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"превышено время ожидания ({timeout} с)"}
    if p.returncode != 0:
        out = (p.stderr or p.stdout).strip()
        tail = out.splitlines()[-3:]
        error = describe_returncode(p.returncode)
        for pattern, meaning in KNOWN_ERRORS:
            if pattern in out:
                error = meaning
                break
        m = re.search(r"No module named '([^']+)'", out)
        if m:
            error = f"не найден модуль {m.group(1)}: окружение установлено не полностью"
        return {
            "ok": False,
            "returncode": p.returncode,
            "error": error,
            "stderr_tail": tail,
        }
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    try:
        data = json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"ok": False, "error": "проба не вернула результат", "stdout_tail": lines[-3:]}
    data.setdefault("ok", True)
    return data


def installed_version(dist: str):
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover
        return None
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def load_pins() -> dict:
    """{группа: {пакет: версия}} из pyproject.toml (работает и без tomllib)."""
    text = read_text(str(ROOT / "pyproject.toml"))
    groups = {}
    try:
        import tomllib  # Python >= 3.11

        data = tomllib.loads(text)
        raw = data.get("dependency-groups", {})
    except ImportError:
        raw, current = {}, None
        in_groups = False
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("["):
                in_groups = s == "[dependency-groups]"
                current = None
                continue
            if not in_groups:
                continue
            m = re.match(r"^([A-Za-z0-9_\-]+)\s*=\s*\[", s)
            if m:
                current = m.group(1)
                raw[current] = []
            for req in re.findall(r'"([^"]+)"', s):
                if current:
                    raw[current].append(req)
    for group, reqs in raw.items():
        pins = {}
        for req in reqs:
            if not isinstance(req, str):
                continue
            m = re.match(r"^\s*([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*==\s*([^\s;]+)", req)
            if m:
                pins[normalize(m.group(1))] = m.group(3)
        groups[group] = pins
    return groups


# --------------------------------------------------------------------------- #
# Система и процессор
# --------------------------------------------------------------------------- #
def detect_container() -> bool:
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    return any(k in read_text("/proc/1/cgroup") for k in ("docker", "containerd", "kubepods", "libpod"))


def detect_wsl() -> bool:
    return "microsoft" in read_text("/proc/version").lower()


def detect_cloud() -> str:
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "Colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or "KAGGLE_URL_BASE" in os.environ:
        return "Kaggle"
    return ""


def detect_virtualization(cpu_flags: set) -> str:
    """Название гипервизора, «тип не опознан» или пустая строка, если не ВМ."""
    vendor = read_text("/sys/class/dmi/id/sys_vendor").strip()
    product = read_text("/sys/class/dmi/id/product_name").strip()
    known = {
        "VMware": "VMware",
        "innotek": "VirtualBox",
        "Oracle": "VirtualBox",
        "QEMU": "QEMU/KVM",
        "Xen": "Xen",
        "Parallels": "Parallels",
        "Apple": "Apple Virtualization",
    }
    for needle, name in known.items():
        if needle in vendor or needle in product:
            return name
    if "Microsoft" in vendor and "Virtual" in product:
        return "Hyper-V"
    if "hypervisor" in cpu_flags:
        return vendor or "тип не опознан"
    return ""


def linux_cpu() -> tuple:
    text = read_text("/proc/cpuinfo")
    flags, model = set(), ""
    for line in text.splitlines():
        key, _, val = line.partition(":")
        key = key.strip().lower()
        if key in ("flags", "features") and not flags:
            flags = set(val.split())
        if key in ("model name", "cpu model", "hardware") and not model:
            model = val.strip()
    return model, flags


def mac_cpu() -> tuple:
    def sysctl(name: str) -> str:
        try:
            return subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, timeout=5
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    model = sysctl("machdep.cpu.brand_string")
    feats = (sysctl("machdep.cpu.features") + " " + sysctl("machdep.cpu.leaf7_features")).lower()
    flags = set(feats.replace(".", "_").split())
    if "avx1_0" in flags:
        flags.add("avx")
    if sysctl("sysctl.proc_translated") == "1":
        flags.add("__rosetta__")
    return model, flags


def windows_cpu() -> tuple:
    flags = set()
    try:
        import ctypes

        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        if k32.IsProcessorFeaturePresent(39):  # PF_AVX_INSTRUCTIONS_AVAILABLE
            flags.add("avx")
        if k32.IsProcessorFeaturePresent(40):  # PF_AVX2_INSTRUCTIONS_AVAILABLE
            flags.add("avx2")
    except Exception:
        flags.add("__unknown__")
    return platform.processor(), flags


X86_V2 = {"sse4_2", "popcnt", "ssse3", "cx16"}
X86_V3 = {"avx", "avx2", "bmi1", "bmi2", "fma", "movbe", "f16c"}


def x86_level(flags: set) -> str:
    if not X86_V2 <= flags:
        return "x86-64-v1"
    if not X86_V3 <= flags:
        return "x86-64-v2"
    if {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"} <= flags:
        return "x86-64-v4"
    return "x86-64-v3"


def check_system(r: Report) -> dict:
    r.start("1. Система")
    machine = platform.machine().lower()
    is_arm = machine in ("arm64", "aarch64")
    sysname = platform.system()

    if sysname == "Linux":
        model, flags = linux_cpu()
    elif sysname == "Darwin":
        model, flags = mac_cpu()
    elif sysname == "Windows":
        model, flags = windows_cpu()
    else:
        model, flags = platform.processor(), set()

    container = detect_container() if sysname == "Linux" else False
    wsl = detect_wsl() if sysname == "Linux" else False
    virt = detect_virtualization(flags) if sysname == "Linux" else ""
    cloud = detect_cloud()
    image = os.environ.get("RL_COURSE_IMAGE", "")

    where = []
    if cloud:
        where.append(cloud)
    if container:
        where.append(f"Docker-контейнер{f' ({image})' if image else ''}")
    if wsl:
        where.append("WSL2")
    if virt and not wsl:
        where.append(f"виртуальная машина: {virt}")
    os_desc = f"{sysname} {platform.release()}"
    if sysname == "Linux":
        m = re.search(r'PRETTY_NAME="([^"]+)"', read_text("/etc/os-release"))
        if m:
            os_desc = f"{m.group(1)}, ядро {platform.release()}"
    r.add("ОС", OK, f"{os_desc}; {machine}" + (f"; {', '.join(where)}" if where else ""))
    r.add("Процессор", OK, model or "не определён")

    facts = {
        "os": sysname,
        "os_desc": os_desc,
        "arch": machine,
        "container": container,
        "cloud": cloud,
        "image": image,
        "wsl": wsl,
        "virtualization": virt,
        "cpu_model": model,
    }

    # --- AVX ---
    if is_arm:
        r.add("AVX", NA, "ARM-процессор: AVX не нужен, используются инструкции NEON")
        facts.update(avx=None, avx2=None, x86_level=None)
    elif "__unknown__" in flags:
        r.add("AVX", WARN, "не удалось определить набор инструкций")
        facts.update(avx=None, avx2=None, x86_level=None)
    elif "__rosetta__" in flags:
        r.add(
            "AVX",
            WARN,
            "Python для x86 запущен через Rosetta на Apple Silicon: AVX недоступен",
            "Поставьте Python для arm64 (uv делает это сам) — тогда AVX не нужен.",
        )
        facts.update(avx=False, avx2=False, x86_level=None, rosetta=True)
    else:
        avx, avx2 = "avx" in flags, "avx2" in flags
        level = x86_level(flags) if sysname == "Linux" else None
        facts.update(avx=avx, avx2=avx2, x86_level=level)
        lvl = f" ({level})" if level else ""
        if level == "x86-64-v1":
            r.add(
                "x86-64-v2",
                FAIL,
                "нет SSE4.2/POPCNT: процессор ниже уровня x86-64-v2",
                "NumPy >= 2.4 на таком процессоре падает с Illegal instruction — не работает "
                "даже v0. Если это ВМ: смените тип процессора (Proxmox/QEMU: `host` или "
                f"`x86-64-v2-AES`, а не `kvm64`/`qemu64`). См. {TROUBLESHOOTING}.",
            )
        if avx and avx2:
            r.add("AVX", OK, f"AVX и AVX2 есть{lvl}")
        else:
            missing = ", ".join(x for x, ok in (("AVX", avx), ("AVX2", avx2)) if not ok)
            if virt or wsl:
                hint = (
                    f"Нет {missing}, и это виртуальная машина ({virt or 'WSL2'}). Почти всегда "
                    "AVX есть у железа, но его скрывает гипервизор. Для практик 1–7 это не "
                    "важно. С практики 8 (MuJoCo, JAX) — важно: см. "
                    f"{TROUBLESHOOTING}, раздел «AVX»."
                )
            else:
                hint = (
                    f"Нет {missing}. Для практик 1–7 это не важно. MuJoCo и JAX без AVX не "
                    f"работают: для практик 8+ понадобится Colab/Kaggle. См. {TROUBLESHOOTING}."
                )
            r.add("AVX", WARN, f"нет {missing}{lvl}", hint)
    facts["cpu_flags_relevant"] = sorted(
        f for f in flags if f in X86_V2 | X86_V3 | {"avx512f", "hypervisor"}
    )
    return facts


# --------------------------------------------------------------------------- #
# Python и пакеты
# --------------------------------------------------------------------------- #
SMOKE_V0 = r"""
import json, os, tempfile
import numpy as np
rng = np.random.default_rng(0)
a = rng.standard_normal((256, 256))
np.linalg.inv(a @ a.T + np.eye(256))
import gymnasium as gym
res = {}
for env_id in ("CartPole-v1", "FrozenLake-v1"):
    env = gym.make(env_id)
    obs, info = env.reset(seed=0)
    for _ in range(10):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    env.close()
    res[env_id] = "ok"
env = gym.make("CartPole-v1", render_mode="rgb_array")
env.reset(seed=0)
frame = env.render()
env.close()
res["render_rgb_array"] = list(frame.shape)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.plot(np.cumsum(rng.random(100)))
path = os.path.join(tempfile.gettempdir(), "rl_course_doctor.png")
fig.savefig(path)
res["matplotlib"] = "ok"
try:
    from numpy._core._multiarray_umath import __cpu_features__ as feats
    res["numpy_avx_dispatch"] = sorted(k for k, v in feats.items() if v and k.startswith("AVX"))
except Exception:
    pass
print(json.dumps(res))
"""


def check_python_and_v0(r: Report, pins: dict, timeout: int, cloud: str = "") -> dict:
    """Готовность v0 решает рабочая проверка (SMOKE_V0), а не точное совпадение версий.

    Расхождение с lock-файлом — предупреждение: так бывает в Colab/Kaggle и при
    ручной установке, а код практик 1–7 от этого обычно не ломается.
    """
    r.start("2. Python и окружение v0 (практики 1–7)")
    want = read_text(str(ROOT / ".python-version")).strip() or "3.13"
    have = f"{sys.version_info.major}.{sys.version_info.minor}"
    facts = {"python": platform.python_version(), "python_expected": want, "executable": sys.executable}
    if have == want:
        r.add("Python", OK, f"{platform.python_version()} ({sys.executable})")
    elif have == "3.12":
        r.add(
            "Python",
            WARN,
            f"{platform.python_version()}, а у курса {want}",
            "3.12 допустим (так в Colab), но основное окружение курса — 3.13.",
        )
    else:
        r.add(
            "Python",
            WARN,
            f"{platform.python_version()}, а у курса {want}",
            "Эта версия курсом не поддерживается. Запустите скрипт внутри окружения курса: "
            "`uv run python scripts/doctor.py` или команду `doctor` в Docker-образе.",
        )

    venv = os.environ.get("VIRTUAL_ENV") or (sys.prefix if sys.prefix != sys.base_prefix else "")
    facts["venv"] = venv
    if not venv and not cloud:
        r.add(
            "Окружение",
            WARN,
            "скрипт запущен не из виртуального окружения курса",
            "Используйте `uv run python scripts/doctor.py` или Docker-образ.",
        )

    pkg_facts, missing_v0, mismatched = {}, [], []
    for group in ("base", "v0"):
        for name, ver in sorted(pins.get(group, {}).items()):
            got = installed_version(name)
            pkg_facts[name] = got
            if got is None:
                if group == "v0":
                    missing_v0.append(name)
                    r.add(name, FAIL, f"не установлен (нужен {ver})")
                elif cloud:
                    r.add(name, NA, f"не установлен; в {cloud} не нужен")
                else:
                    r.add(name, WARN, f"не установлен (нужен {ver}) — без него не открыть ноутбуки / TensorBoard")
            elif got != ver:
                mismatched.append(name)
                r.add(name, WARN, f"{got}, а в lock-файле {ver}")
            else:
                r.add(name, OK, got)
    facts["packages"] = pkg_facts
    facts["version_mismatch"] = mismatched
    if mismatched:
        hint = (f"В {cloud} это ожидаемо: версии задаёт платформа." if cloud else
                "Окружение не из lock-файла. Для практик 1–7 это обычно не мешает; чтобы совпало "
                "с курсом — `uv sync --locked` или Docker-образ.")
        r.add("Версии", WARN, f"не совпадают с lock-файлом: {', '.join(mismatched)}", hint)

    ok_all = False
    if not missing_v0:
        res = run_probe(SMOKE_V0, timeout)
        if res.get("ok"):
            ok_all = True
            r.add("Проверка v0", OK, "numpy, Gymnasium (CartPole, FrozenLake, rgb_array) и matplotlib работают")
        else:
            r.add("Проверка v0", FAIL, res.get("error", "ошибка"), " | ".join(res.get("stderr_tail", [])))
        facts["smoke"] = res
    else:
        r.add("Проверка v0", FAIL, "пропущена: не хватает пакетов",
              "Установите окружение: `uv sync --locked` или Docker-образ (см. README).")
    facts["v0_ready"] = ok_all
    return facts


# --------------------------------------------------------------------------- #
# v1: torch / MuJoCo / JAX — диагностика, а не установка
# --------------------------------------------------------------------------- #
PROBE_TORCH = r"""
import json, torch
a = torch.randn(256, 256)
(a @ a).sum().item()
res = {"version": torch.__version__, "cuda_build": torch.version.cuda,
       "cpu_capability": None, "cuda": False, "mps": False}
try:
    res["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
except Exception:
    pass
if torch.cuda.is_available():
    res["cuda"] = True
    res["cuda_device"] = torch.cuda.get_device_name(0)
    x = torch.randn(512, 512, device="cuda")
    (x @ x).sum().item()
    res["cuda_matmul"] = "ok"
if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    res["mps"] = True
print(json.dumps(res))
"""

PROBE_MUJOCO = r"""
import json, mujoco
xml = '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for _ in range(100):
    mujoco.mj_step(m, d)
print(json.dumps({"version": mujoco.__version__, "z_after_100_steps": float(d.qpos[2])}))
"""

PROBE_JAX = r"""
import json, jax, jax.numpy as jnp
x = jnp.arange(1000.0)
float(jax.jit(lambda v: (v * v).sum())(x))
print(json.dumps({"version": jax.__version__, "devices": [str(d) for d in jax.devices()]}))
"""


def check_v1(r: Report, cpu: dict, timeout: int) -> dict:
    r.start("3. Готовность к v1 (практики 8+): PyTorch, MuJoCo, JAX")
    facts = {}
    avx = cpu.get("avx")
    below_v2 = cpu.get("x86_level") == "x86-64-v1"
    for dist, label, code in (
        ("torch", "PyTorch", PROBE_TORCH),
        ("mujoco", "MuJoCo", PROBE_MUJOCO),
        ("jax", "JAX", PROBE_JAX),
    ):
        ver = installed_version(dist)
        if ver is None:
            if below_v2:
                pred = "по флагам процессора НЕ запустится: процессор ниже x86-64-v2"
                status = WARN
            elif avx is False and dist in ("mujoco", "jax"):
                pred = "по флагам процессора НЕ запустится: нужен AVX"
                status = WARN
            elif avx is False and dist == "torch":
                pred = "по флагам процессора: вероятно, запустится в медленном режиме без AVX"
                status = NA
            else:
                pred = "по флагам процессора должен запуститься"
                status = NA
            r.add(label, status, f"не установлен (в v0 так и должно быть); {pred}")
            facts[dist] = {"installed": False, "prediction": pred}
            continue
        res = run_probe(code, timeout)
        res["installed"] = ver
        facts[dist] = res
        if not res.get("ok"):
            r.add(label, FAIL, f"{ver}: {res.get('error')}", " | ".join(res.get("stderr_tail", [])))
            continue
        extra = ""
        if dist == "torch":
            extra = f"; CPU-ядра: {res.get('cpu_capability')}"
            if res.get("cuda"):
                extra += f"; CUDA: {res.get('cuda_device')}"
            elif res.get("mps"):
                extra += "; MPS (Apple GPU) доступна"
        if dist == "jax":
            extra = f"; устройства: {', '.join(res.get('devices', []))}"
        r.add(label, OK, f"{ver} работает{extra}")
    return facts


# --------------------------------------------------------------------------- #
# GPU
# --------------------------------------------------------------------------- #
PROBE_CUDA_DRIVER = r"""
import ctypes, json, sys
names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
lib = None
for n in names:
    try:
        lib = ctypes.CDLL(n); break
    except OSError:
        pass
if lib is None:
    print(json.dumps({"driver": False})); sys.exit(0)
res = {"driver": True}
rc = lib.cuInit(0)
if rc != 0:
    res["error"] = f"cuInit вернул код {rc}"
    print(json.dumps(res)); sys.exit(0)
v = ctypes.c_int(); lib.cuDriverGetVersion(ctypes.byref(v))
res["driver_cuda"] = f"{v.value // 1000}.{(v.value % 1000) // 10}"
n = ctypes.c_int(); lib.cuDeviceGetCount(ctypes.byref(n))
devs = []
for i in range(n.value):
    dev = ctypes.c_int(); lib.cuDeviceGet(ctypes.byref(dev), i)
    name = ctypes.create_string_buffer(256); lib.cuDeviceGetName(name, 256, dev)
    major = ctypes.c_int(); minor = ctypes.c_int()
    lib.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)
    lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)
    mem = ctypes.c_size_t(); lib.cuDeviceTotalMem_v2(ctypes.byref(mem), dev)
    devs.append({"name": name.value.decode(errors="replace"),
                 "cc": f"{major.value}.{minor.value}", "mem_gb": round(mem.value / 2**30, 1)})
res["devices"] = devs
print(json.dumps(res))
"""

PCI_VENDORS = {
    "0x10de": "NVIDIA",
    "0x1002": "AMD",
    "0x8086": "Intel",
    "0x15ad": "VMware SVGA (виртуальная)",
    "0x80ee": "VirtualBox (виртуальная)",
    "0x1af4": "virtio (виртуальная)",
    "0x1234": "QEMU std VGA (виртуальная)",
    "0x1414": "Hyper-V (виртуальная)",
    "0x1b36": "QEMU (виртуальная)",
}


def pci_display_devices() -> list:
    out = []
    base = Path("/sys/bus/pci/devices")
    if not base.is_dir():
        return out
    for dev in sorted(base.iterdir()):
        cls = read_text(str(dev / "class")).strip()
        if not cls.startswith("0x03"):  # 0x03xxxx — display controller
            continue
        vendor = read_text(str(dev / "vendor")).strip()
        out.append({"slot": dev.name, "vendor": PCI_VENDORS.get(vendor, vendor), "vendor_id": vendor})
    return out


def check_gpu(r: Report, sys_facts: dict, v1: dict, timeout: int) -> dict:
    r.start("4. GPU")
    facts = {}
    sysname = sys_facts["os"]

    if sysname == "Linux":
        pci = pci_display_devices()
        facts["pci_display"] = pci
        if pci:
            desc = ", ".join(f"{d['vendor']} [{d['slot']}]" for d in pci)
            r.add("Видеоадаптеры (PCI)", OK if any(d["vendor_id"] == "0x10de" for d in pci) else NA, desc)
        facts["dev_dxg"] = os.path.exists("/dev/dxg")
        facts["dev_nvidia"] = os.path.exists("/dev/nvidia0")
        if facts["dev_dxg"]:
            r.add("/dev/dxg", OK, "есть: проброс GPU из Windows через WSL2 (GPU-PV)")

    if sysname in ("Linux", "Windows"):
        res = run_probe(PROBE_CUDA_DRIVER, timeout)
        facts["cuda_driver"] = res
        if res.get("ok") and res.get("driver") and res.get("devices"):
            names = "; ".join(f"{d['name']} (CC {d['cc']}, {d['mem_gb']} ГБ)" for d in res["devices"])
            r.add("NVIDIA CUDA", OK, f"драйвер поддерживает CUDA до {res.get('driver_cuda')}; {names}")
            torch_cuda = (v1.get("torch") or {}).get("cuda_build")
            if torch_cuda and res.get("driver_cuda"):
                need = tuple(int(x) for x in torch_cuda.split(".")[:2])
                have = tuple(int(x) for x in res["driver_cuda"].split(".")[:2])
                if have < need:
                    r.add(
                        "Драйвер vs PyTorch",
                        WARN,
                        f"PyTorch собран под CUDA {torch_cuda}, драйвер — до {res['driver_cuda']}",
                        "Обновите драйвер NVIDIA на хосте (в Windows — драйвер для Windows, не в WSL).",
                    )
        elif res.get("ok") and res.get("driver"):
            r.add("NVIDIA CUDA", WARN, f"драйвер найден, но GPU не доступна: {res.get('error', 'устройств 0')}")
        elif res.get("ok"):
            hint = ""
            if sys_facts.get("container") and (facts.get("dev_dxg") or any(
                d["vendor_id"] == "0x10de" for d in facts.get("pci_display", []))):
                hint = "GPU в системе есть, но не проброшена в контейнер: запускайте с `--gpus all`."
            elif sys_facts.get("container") and sys_facts.get("image") not in ("v0", "base"):
                hint = "Если GPU NVIDIA есть: контейнер должен быть запущен с `--gpus all`."
            r.add("NVIDIA CUDA", NA, "драйвер CUDA не найден — работаем на CPU", hint)
        else:
            r.add("NVIDIA CUDA", WARN, f"проверка драйвера упала: {res.get('error')}")
    elif sysname == "Darwin":
        if sys_facts["arch"] == "arm64":
            mps = (v1.get("torch") or {}).get("mps")
            if mps:
                r.add("Apple GPU (MPS)", OK, "доступна для PyTorch")
            else:
                r.add("Apple GPU (MPS)", NA, "будет доступна для PyTorch при нативной установке (в Docker — нет)")
        else:
            r.add("GPU", NA, "Mac на Intel: ускорение для PyTorch недоступно, работаем на CPU")
    return facts


# --------------------------------------------------------------------------- #
# Файлы и volume
# --------------------------------------------------------------------------- #
def mount_fstype(path: Path) -> str:
    best, fstype = "", ""
    for line in read_text("/proc/mounts").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt = parts[1].replace("\\040", " ")
        p = str(path)
        inside = p == mnt or mnt == "/" or p.startswith(mnt.rstrip("/") + "/")
        if inside and len(mnt) > len(best):
            best, fstype = mnt, parts[2]
    return fstype


WORKSPACE_MISSING = os.environ.get("RL_DOCTOR_WORKSPACE_MISSING") == "1"


def check_files(r: Report, sys_facts: dict) -> dict:
    r.start("5. Папка курса и сохранение результатов")
    facts = {"root": str(ROOT)}
    if WORKSPACE_MISSING:
        facts["runs_writable"] = False
        facts["workspace_mounted"] = False
        r.add(
            "Папка курса",
            FAIL,
            "не подключена в контейнер: в /workspace пусто, результаты некуда сохранять",
            "Запускайте контейнер из папки репозитория с флагом "
            '`-v "$PWD":/workspace` (Windows PowerShell: `-v "${PWD}:/workspace"`), '
            "например: docker run --rm -it -v \"$PWD\":/workspace --user \"$(id -u):$(id -g)\" "
            f"<образ> doctor. См. README и {TROUBLESHOOTING}, раздел «Права на файлы».",
        )
        return facts
    runs = ROOT / "runs"
    try:
        runs.mkdir(exist_ok=True)
        probe = runs / ".doctor-write-test"
        probe.write_text("ok", encoding="utf-8")
        st = probe.stat()
        probe.unlink()
        facts["runs_writable"] = True
        r.add("runs/", OK, f"запись работает ({runs})")
    except OSError as e:
        facts["runs_writable"] = False
        r.add(
            "runs/",
            FAIL,
            f"нет записи: {e}",
            "В Docker на Linux запускайте контейнер с `--user $(id -u):$(id -g)`.",
        )
        st = None

    if hasattr(os, "getuid"):
        uid = os.getuid()
        owner = ROOT.stat().st_uid
        facts.update(uid=uid, root_owner_uid=owner)
        if uid == 0 and owner != 0:
            r.add(
                "Пользователь",
                WARN,
                f"процесс работает от root, а папка курса принадлежит UID {owner}",
                "Файлы в runs/ на хосте окажутся у root. Запускайте с `--user $(id -u):$(id -g)`.",
            )
        elif uid != owner and sys_facts.get("container"):
            r.add(
                "Пользователь",
                WARN,
                f"UID процесса {uid}, владелец папки {owner}",
                "Если файлы на хосте будут недоступны — запускайте с `--user $(id -u):$(id -g)`.",
            )
        else:
            r.add("Пользователь", OK, f"UID {uid} совпадает с владельцем папки")

    if sys_facts["os"] == "Linux":
        fstype = mount_fstype(ROOT)
        facts["fstype"] = fstype
        slow = fstype in ("9p", "drvfs") or (sys_facts.get("wsl") and str(ROOT).startswith("/mnt/"))
        if slow:
            r.add(
                "Файловая система",
                WARN,
                f"папка курса на диске Windows ({fstype or '/mnt/...'}) — это медленно",
                "Склонируйте репозиторий внутрь WSL (например, в ~/rl-course).",
            )
        elif sys_facts.get("container"):
            r.add("Файловая система", OK, f"{fstype or '?'}; папка курса подключена в контейнер")
    return facts


# --------------------------------------------------------------------------- #
# Сеть
# --------------------------------------------------------------------------- #
SITES = [
    ("pypi.org", "https://pypi.org/simple/pip/"),
    ("github.com", "https://github.com/"),
    ("ghcr.io", "https://ghcr.io/v2/"),
    ("Docker Hub", "https://registry-1.docker.io/v2/"),
    ("Google Colab", "https://colab.research.google.com/"),
    ("Kaggle", "https://www.kaggle.com/"),
]


def check_network(r: Report, timeout: int) -> dict:
    r.start("6. Доступ к сервисам")
    import urllib.error
    import urllib.request

    facts = {}
    for name, url in SITES:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "rl-course-doctor"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                code = resp.status
        except urllib.error.HTTPError as e:
            code = e.code  # ответ сервера — значит, доступ есть
        except Exception as e:  # noqa: BLE001
            reason = getattr(e, "reason", None) or e
            facts[name] = f"нет доступа: {str(reason)[:100] or type(e).__name__}"
            r.add(name, WARN, facts[name])
            continue
        facts[name] = code
        r.add(name, OK, f"доступен (HTTP {code})")
    return facts


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true", help="не проверять доступ к сайтам")
    ap.add_argument("--ascii", action="store_true", help="без эмодзи")
    ap.add_argument("--timeout", type=int, default=300, help="таймаут одной пробы, с")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ascii_only = args.ascii or os.environ.get("RL_DOCTOR_ASCII") == "1"

    r = Report(ascii_only)
    print(f"RL course doctor {DOCTOR_VERSION}  —  {_dt.datetime.now().isoformat(timespec='seconds')}")
    pins = load_pins()
    sys_f = check_system(r)
    py_f = check_python_and_v0(r, pins, args.timeout, sys_f.get("cloud", ""))
    v1_f = check_v1(r, sys_f, args.timeout)
    gpu_f = check_gpu(r, sys_f, v1_f, min(args.timeout, 60))
    files_f = check_files(r, sys_f)
    net_f = {} if args.offline else check_network(r, 8)

    # ---- итог ----
    r.start("ИТОГ")
    v0_ready = py_f["v0_ready"] and files_f.get("runs_writable", False)
    fail_icon = r.icons[FAIL].strip()
    r.add("v0, практики 1–7", OK if v0_ready else FAIL, "готово" if v0_ready else f"НЕ готово — см. {fail_icon} выше")

    avx = sys_f.get("avx")
    mj = v1_f.get("mujoco", {})
    if mj.get("installed") and mj.get("ok"):
        v1_status, v1_msg = OK, "MuJoCo работает"
    elif mj.get("installed"):
        v1_status, v1_msg = FAIL, "MuJoCo установлен, но падает"
    elif sys_f.get("x86_level") == "x86-64-v1":
        v1_status, v1_msg = WARN, "процессор ниже x86-64-v2: не запустится ни v0, ни v1 — исправить ВМ (см. troubleshooting)"
    elif avx is False:
        v1_status, v1_msg = WARN, "без AVX MuJoCo не запустится: исправить ВМ или использовать Colab/Kaggle"
    else:
        v1_status, v1_msg = OK, "по флагам процессора ожидается, что всё запустится"
    r.add("v1, практики 8+ (прогноз)", v1_status, v1_msg)

    drv = gpu_f.get("cuda_driver", {})
    if drv.get("devices"):
        r.add("Ускоритель", OK, "NVIDIA CUDA")
    elif (v1_f.get("torch") or {}).get("mps"):
        r.add("Ускоритель", OK, "Apple MPS")
    else:
        r.add("Ускоритель", NA, "нет — всё работает на CPU, просто медленнее")

    report = {
        "doctor_version": DOCTOR_VERSION,
        "time": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "verdict": {"v0_ready": v0_ready, "v1_forecast": v1_status, "gpu": bool(drv.get("devices"))},
        "system": sys_f,
        "python": py_f,
        "v1": v1_f,
        "gpu": gpu_f,
        "files": files_f,
        "network": net_f,
        "items": r.items,
    }
    blob = json.dumps(report, ensure_ascii=False, default=str)
    home = str(Path.home())
    if len(home) > 1:  # имя пользователя из путей в отчёт не попадает
        blob = blob.replace(json.dumps(home)[1:-1], "~")
        report = json.loads(blob)
    print("\nСкопируйте блок ниже целиком и сдайте как результат Задания 0:")
    print("----- BEGIN RL-COURSE DOCTOR REPORT -----")
    print(blob)
    print("----- END RL-COURSE DOCTOR REPORT -----")
    if WORKSPACE_MISSING:
        return 0 if v0_ready else 1
    try:
        out = ROOT / "runs" / "doctor"
        out.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        (out / f"doctor-{stamp}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    except OSError:
        pass
    return 0 if v0_ready else 1


if __name__ == "__main__":
    sys.exit(main())
