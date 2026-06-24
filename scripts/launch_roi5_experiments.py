from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    log_dir = ROOT / "outputs" / "deep_experiments" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"roi5_{stamp}.python_launcher.log"
    command = [
        sys.executable,
        "-u",
        "scripts/run_deep_experiments.py",
        "--stages",
        "normalized",
        "deep_rect",
        "deep_soft_mask",
        "--backbones",
        "tiny",
        "resnet18",
        "--skip-normalized-tiny",
        "--epochs",
        "30",
        "--resnet18-epochs",
        "40",
        "--tiny-batch-size",
        "32",
        "--resnet18-batch-size",
        "16",
        "--output-root",
        "outputs/deep_experiments",
    ]
    log_handle = log_path.open("w", encoding="utf-8", buffering=1)
    log_handle.write(f"ROI5 launched at {datetime.now().isoformat()}\n")
    log_handle.write(f"Python: {sys.executable}\n")
    log_handle.write("Command: " + " ".join(command) + "\n\n")
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        kwargs["close_fds"] = False  # needed on Windows to inherit the log handle
    else:
        kwargs["start_new_session"] = True  # detach on Linux/macOS
        kwargs["close_fds"] = True
        kwargs["pass_fds"] = [log_handle.fileno()]
    proc = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        **kwargs,
    )
    print(f"started_pid={proc.pid}")
    print(f"log={log_path}")


if __name__ == "__main__":
    main()
