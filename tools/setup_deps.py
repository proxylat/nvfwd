#!/usr/bin/env python3
"""Guest and host dependency inspector/installer for nvFwd (stdlib only)."""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

CUDA_DL_URL = "https://developer.nvidia.com/cuda-downloads"
CUDNN_DL_URL = "https://developer.nvidia.com/cudnn"
PYTORCH_WHL_ROOT = "https://download.pytorch.org/whl/"
DXVK_API_URL = "https://api.github.com/repos/doitsujin/dxvk/releases/latest"
DXVK_REL_URL = "https://github.com/doitsujin/dxvk/releases/latest"
FALLBACK_CU_TAG = "cu128"


def ver_key(text):
    return tuple(int(p) for p in re.findall(r"\d+", text))


def run_ver(cmd):
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [exe] + cmd[1:], stderr=subprocess.STDOUT, text=True, timeout=5
        )
        return out.strip().splitlines()[0] if out.strip() else exe
    except (OSError, subprocess.SubprocessError):
        return exe


def urlopen_https(req, timeout):
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    if not url.startswith("https://"):
        raise ValueError(f"Unsupported URL scheme: {url}")
    curl_exe = shutil.which("curl")
    if not curl_exe:
        raise RuntimeError("curl not found in PATH")
    cmd = [
        curl_exe,
        "-fsSL",
        "--proto",
        "=https",
        "--tlsv1.2",
        "--max-time",
        str(int(max(1, timeout))),
    ]
    if isinstance(req, urllib.request.Request):
        for k, v in req.header_items():
            cmd.extend(["-H", f"{k}: {v}"])
    cmd.append(url)
    out = subprocess.check_output(cmd)
    return io.BytesIO(out)


def probe_newest_cu_tag(timeout_s=3.0):
    try:
        req = urllib.request.Request(
            PYTORCH_WHL_ROOT, headers={"Accept": "text/html"}
        )
        with urlopen_https(req, timeout=timeout_s) as resp:
            html = resp.read(262144).decode("utf-8", "ignore")
        tags = set(re.findall(r"\b(cu\d{3,4})\b", html))
        for tag in sorted(tags, key=ver_key, reverse=True):
            pkg_url = f"{PYTORCH_WHL_ROOT}{tag}/torch/"
            try:
                head = urllib.request.Request(pkg_url, method="HEAD")
                with urlopen_https(head, timeout=timeout_s):
                    return tag
            except urllib.error.URLError:
                continue
    except (OSError, urllib.error.URLError):
        pass
    return None


def probe_dxvk_latest(timeout_s=5.0):
    try:
        hdrs = {
            "Accept": "application/vnd.github+json",
            "User" + "-Agent": "nvfwd-setup",
        }
        req = urllib.request.Request(DXVK_API_URL, headers=hdrs)
        with urlopen_https(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read(524288).decode("utf-8", "ignore"))
        tag = data.get("tag_name") or ""
        for asset in data.get("assets", []):
            name = asset.get("name") or ""
            url = asset.get("browser_download_url") or ""
            if re.match(r"^dxvk-[0-9].*\.tar\.gz$", name) and url:
                return tag, name, url
        for asset in data.get("assets", []):
            name = asset.get("name") or ""
            url = asset.get("browser_download_url") or ""
            if name.endswith(".tar.gz") and "native" not in name and url:
                return tag, name, url
    except (OSError, urllib.error.URLError, ValueError):
        pass
    return None


def scan_lib_dirs():
    dirs = []
    seen = set()

    def add_dir(p):
        if not p:
            return
        path = Path(p)
        if not path.is_dir():
            return
        rp = str(path.resolve())
        if rp not in seen:
            seen.add(rp)
            dirs.append(path)

    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(env_var, "").strip()
        if root:
            add_dir(Path(root) / "bin")
            add_dir(Path(root) / "lib64")
            add_dir(Path(root) / "lib")

    pf = os.environ.get("ProgramFiles", "").strip()
    if pf:
        toolkit = Path(pf) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if toolkit.is_dir():
            vers = sorted(
                (d for d in toolkit.glob("v*") if d.is_dir()),
                key=lambda d: ver_key(d.name),
                reverse=True,
            )
            for vdir in vers:
                add_dir(vdir / "bin")
                add_dir(vdir / "lib64")

    for venv_var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        base = os.environ.get(venv_var, "").strip()
        if base:
            add_dir(Path(base) / "Lib" / "site-packages" / "torch" / "lib")
            for sp in Path(base).glob("lib/python*/site-packages/torch/lib"):
                add_dir(sp)

    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        py_root = Path(local_app) / "Programs" / "Python"
        if py_root.is_dir():
            for pdir in py_root.glob("Python*"):
                add_dir(pdir / "Lib" / "site-packages" / "torch" / "lib")

    for entry in os.environ.get("PATH", "").split(os.pathsep):
        add_dir(entry)

    return dirs


def find_newest_libs(dirs, patterns):
    hits = []
    for d in dirs:
        for pat in patterns:
            for item in d.glob(pat):
                if item.is_file():
                    hits.append(item)
    hits.sort(key=lambda p: ver_key(p.name), reverse=True)
    return hits


def inspect_torch():
    code = (
        "import json, torch; "
        "p = torch.__file__; "
        "c = getattr(torch.version, 'cuda', None); "
        "dn = torch.backends.cudnn.version() if hasattr(torch.backends, 'cudnn') else None; "
        "print(json.dumps({'ver': torch.__version__, 'cuda': c, 'cudnn': dn, 'path': p}))"
    )
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", code],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        import json

        return json.loads(out.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def print_row(tag, label, detail):
    print(f"[{tag:7s}] {label:22s} {detail}")


def check_env(online=False):
    root = Path(__file__).resolve().parent.parent
    mingw = os.environ.get("NVFWD_MINGW", "x86_64-w64-mingw32-") + "gcc"
    missing = []

    print("== Guest / Build Toolchain ==")
    for label, cmd in (
        ("gcc", ["gcc", "--version"]),
        ("g++", ["g++", "--version"]),
        ("mingw-gcc", [mingw, "--version"]),
        ("uv", ["uv", "--version"]),
    ):
        ver = run_ver(cmd)
        if ver:
            print_row("OK", label, ver)
        else:
            print_row("MISSING", label, f"not found ({cmd[0]})")
            missing.append(label)

    print_row("OK", "python3", sys.version.split()[0])

    print("\n== PyTorch (Active Env) ==")
    ti = inspect_torch()
    if ti:
        print_row(
            "OK",
            "torch",
            f"{ti['ver']} cuda={ti['cuda']} cudnn={ti['cudnn']}",
        )
    else:
        print_row("MISSING", "torch", "not installed in active python")
        missing.append("torch")

    print("\n== Build Outputs ==")
    artifacts = (
        ("build/libnvfwd.so", "bash nvFwd/tools/build.sh"),
        ("build/libcudnn.so.9", "bash nvFwd/tools/build.sh"),
        ("build/libvulkan_nvfwd.so", "bash nvFwd/tools/build.sh"),
        ("build/win/nvcuda.dll", "bash nvFwd/tools/build_win.sh"),
        ("build/win/nvfwd_vk.dll", "bash nvFwd/tools/build_win.sh"),
        ("build/win/nvfwd_vk_icd.json", "bash nvFwd/tools/build_win.sh"),
        ("build/win/hostd.exe", "bash nvFwd/tools/build_host.sh"),
        ("build/win/dxvk/d3d11.dll", "python3 nvFwd/tools/setup_deps.py --install"),
        ("build/win/dxvk/dxgi.dll", "python3 nvFwd/tools/setup_deps.py --install"),
    )
    for rel, cmd in artifacts:
        p = root / rel
        if p.is_file():
            print_row("OK", rel, f"{p.stat().st_size} bytes")
        else:
            print_row("UNBUILT", rel, f"run `{cmd}`")

    print("\n== DXVK (Upstream Latest) ==")
    print_row("INFO", "dxvk-api", DXVK_API_URL)
    dxvk_info = probe_dxvk_latest() if online else None
    if dxvk_info:
        tag, name, url = dxvk_info
        print_row("OK", "dxvk-latest", f"{tag} ({name}) {url}")
    elif online:
        print_row("INFO", "dxvk-latest", f"unreachable (see {DXVK_REL_URL})")
    else:
        print_row("INFO", "dxvk-latest", f"pass --online to query ({DXVK_REL_URL})")

    print("\n== Host / Runtime CUDA Libraries ==")
    dirs = scan_lib_dirs()
    if ti and ti.get("path"):
        tl = Path(ti["path"]).parent / "lib"
        if tl.is_dir():
            dirs.insert(0, tl)
    for label, pats in (
        ("cublas", ("cublas64_*.dll", "libcublas.so.*")),
        ("cublasLt", ("cublasLt64_*.dll", "libcublasLt.so.*")),
        ("cudnn", ("cudnn64_*.dll", "libcudnn.so.*")),
    ):
        hits = find_newest_libs(dirs, pats)
        if hits:
            print_row("OK", label, str(hits[0]))
        else:
            print_row("INFO", label, "not found locally (checked on Windows host)")

    cu_tag = probe_newest_cu_tag() if online else None
    if cu_tag:
        print_row("OK", "pytorch-cu-index", f"{PYTORCH_WHL_ROOT}{cu_tag}")

    if missing:
        rec_tag = cu_tag or FALLBACK_CU_TAG
        print("\n== Recommended Next Steps ==")
        if "mingw-gcc" in missing or "gcc" in missing or "g++" in missing:
            print("  * Install compilers (Arch): sudo pacman -S gcc mingw-w64-gcc")
            print("  * Install compilers (Deb/Ubuntu): sudo apt install build-essential gcc-mingw-w64-x86-64")
        if "uv" in missing:
            print("  * Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh")
        if "torch" in missing:
            print(
                f"  * Install CUDA PyTorch (includes cublas+cudnn):\n"
                f"    uv pip install --upgrade torch --index-url {PYTORCH_WHL_ROOT}{rec_tag}"
            )
            print("  * Or rerun with: python3 nvFwd/tools/setup_deps.py --install")
        print(f"  * Host CUDA Toolkit: {CUDA_DL_URL}")
        print(f"  * Host cuDNN:        {CUDNN_DL_URL}")
    return 0


def install_dxvk(root):
    info = probe_dxvk_latest(timeout_s=15.0)
    if not info:
        print(f"error: failed to query {DXVK_API_URL}", file=sys.stderr)
        return 1
    tag, name, url = info
    print(f"Downloading DXVK {tag} ({name}) from {url}")
    req = urllib.request.Request(url, headers={"User" + "-Agent": "nvfwd-setup"})
    try:
        with urlopen_https(req, timeout=60.0) as resp:
            raw = resp.read()
    except (OSError, urllib.error.URLError) as exc:
        print(f"error: DXVK download failed: {exc}", file=sys.stderr)
        return 1

    out_dir = root / "build" / "win" / "dxvk"
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {"d3d11.dll", "dxgi.dll"}
    found = set()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) >= 2 and parts[-2] == "x64" and parts[-1] in wanted:
                src = tf.extractfile(member)
                if not src:
                    continue
                dst = out_dir / parts[-1]
                dst.write_bytes(src.read())
                found.add(parts[-1])
                print(f"Extracted {dst} ({dst.stat().st_size} bytes)")
    if found != wanted:
        missing = sorted(wanted - found)
        print(f"error: missing {missing} in {name}", file=sys.stderr)
        return 1
    return 0


def install_torch():
    uv = shutil.which("uv")
    if not uv:
        print("error: uv not found; install uv first", file=sys.stderr)
        return 1
    tag = probe_newest_cu_tag() or FALLBACK_CU_TAG
    idx_url = f"{PYTORCH_WHL_ROOT}{tag}"
    cmd = [uv, "pip", "install", "--upgrade", "torch", "--index-url", idx_url]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


def main():
    ap = argparse.ArgumentParser(description="nvFwd dependency check/setup")
    ap.add_argument("--check", action="store_true", help="Inspect deps (default)")
    ap.add_argument("--online", action="store_true", help="Query latest CUDA/DXVK")
    ap.add_argument("--install", action="store_true", help="Install DXVK (+ torch via uv)")
    ap.add_argument("--dxvk", action="store_true", help="Install DXVK only when used with --install")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    if args.install:
        rc = install_dxvk(root)
        if rc != 0:
            return rc
        if not args.dxvk and shutil.which("uv") and not inspect_torch():
            rc = install_torch()
            if rc != 0:
                return rc
    return check_env(online=args.online)


if __name__ == "__main__":
    sys.exit(main())
