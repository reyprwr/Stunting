"""Set up CUDA and train the thesis-configured IndoBERT-RCNN checkpoint on Windows."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv-gpu"
CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu128"
OUTPUT_CHECKPOINT = ROOT / "checkpoints" / "indobert_rcnn_stunting.pt"


def run(command: list[str], cwd: Path = ROOT, capture_output: bool = False) -> subprocess.CompletedProcess:
    print("+", subprocess.list2cmdline(command), flush=True)
    return subprocess.run(
        command,
        cwd=str(cwd),
        check=True,
        text=True,
        capture_output=capture_output
    )


def venv_python() -> Path:
    return VENV / "Scripts" / "python.exe"


def get_torch_requirement() -> tuple[list[str], str]:
    requirements_path = ROOT / "requirements.txt"
    other_requirements = []
    torch_requirement: Optional[str] = None

    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\s*torch\s*(?:[=<>!~]|$)", line, re.IGNORECASE):
            torch_requirement = line.strip()
        else:
            other_requirements.append(line)

    if not torch_requirement or not torch_requirement.startswith("torch=="):
        raise RuntimeError("requirements.txt must pin torch with an exact == version.")
    return other_requirements, torch_requirement


def require_nvidia_gpu() -> None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        raise RuntimeError("nvidia-smi was not found. CUDA training requires an NVIDIA GPU and driver.")
    result = subprocess.run(
        [executable, "--query-gpu=name", "--format=csv,noheader"],
        text=True,
        capture_output=True
    )
    if result.returncode or not result.stdout.strip():
        raise RuntimeError("No accessible NVIDIA GPU was reported by nvidia-smi.")


def cuda_info(python: Path) -> Optional[dict]:
    probe = (
        "import json, torch; "
        "print(json.dumps({'version': torch.__version__, "
        "'cuda': torch.cuda.is_available(), "
        "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "
        "'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1) "
        "if torch.cuda.is_available() else None}))"
    )
    result = subprocess.run(
        [str(python), "-c", probe],
        cwd=str(ROOT),
        text=True,
        capture_output=True
    )
    if result.returncode:
        return None
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None


def install_environment(cuda_index_url: str) -> tuple[Path, dict]:
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or newer is required for the pinned PyTorch version.")
    require_nvidia_gpu()
    if not VENV.exists() or not venv_python().exists():
        print(f"Creating virtual environment: {VENV}", flush=True)
        venv.EnvBuilder(with_pip=True).create(str(VENV))

    python = venv_python()
    run([str(python), "-m", "pip", "install", "--upgrade", "pip"])

    other_requirements, torch_requirement = get_torch_requirement()
    requirements_file: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            encoding="utf-8",
            delete=False
        ) as temp_file:
            temp_file.write("\n".join(other_requirements) + "\n")
            requirements_file = Path(temp_file.name)
        run([str(python), "-m", "pip", "install", "-r", str(requirements_file)])
    finally:
        if requirements_file is not None:
            requirements_file.unlink(missing_ok=True)

    info = cuda_info(python)
    required_version = torch_requirement.partition("==")[2]
    if not info or not info["cuda"] or not str(info["version"]).startswith(required_version):
        run([
            str(python), "-m", "pip", "install", "--upgrade", "--force-reinstall",
            torch_requirement, "--index-url", cuda_index_url
        ])

    info = cuda_info(python)
    if not info or not info["cuda"]:
        raise RuntimeError(
            "CUDA is not available in the new environment. Install/update the NVIDIA "
            "driver, then rerun this script. Training was not started on CPU."
        )
    if not str(info["version"]).startswith(required_version):
        raise RuntimeError(
            f"Expected PyTorch {required_version} with CUDA support, got {info['version']}."
        )
    return python, info


def ensure_dataset(python: Path) -> None:
    prepared_data = ROOT / "research" / "out" / "data_bersih.xlsx"
    if prepared_data.exists():
        return

    workbooks = list(ROOT.glob("BY NAME BY ADDRESS*.xlsx"))
    if len(workbooks) != 1:
        raise FileNotFoundError(
            "Prepared data is missing. Place the private source workbook in the repo root "
            "or copy research/out/data_bersih.xlsx locally; neither file should be pushed "
            "to GitHub."
        )
    run([
        str(python),
        str(ROOT / "research" / "prepare_data.py"),
        str(workbooks[0])
    ])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install pinned CUDA dependencies and train IndoBERT-RCNN."
    )
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs (thesis setting: 8).")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size (thesis setting: 8).")
    parser.add_argument("--resume-from", type=Path, help="Optional checkpoint to warm-start from.")
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT_CHECKPOINT)
    parser.add_argument("--cuda-index-url", default=CUDA_INDEX_URL)
    args = parser.parse_args()

    if os.name != "nt":
        raise RuntimeError("This setup script is intended for Windows.")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive integers.")

    resume_from = None
    if args.resume_from:
        resume_from = args.resume_from if args.resume_from.is_absolute() else ROOT / args.resume_from
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    if resume_from and not resume_from.is_file():
        raise FileNotFoundError(
            f"Warm-start checkpoint not found: {resume_from}\n"
            "Copy the private e3 checkpoint to this PC; it is intentionally excluded from Git."
        )

    python, gpu = install_environment(args.cuda_index_url)
    ensure_dataset(python)
    print(
        f"Using {gpu['gpu']} ({gpu['vram_gb']} GB VRAM), PyTorch {gpu['version']}; "
        f"batch size {args.batch_size}.",
        flush=True
    )
    print(
        (
            f"Warm-starting from {resume_from} for {args.epochs} epochs; optimizer state is not restored."
            if args.resume_from
            else f"Training from pretrained IndoBERT base weights for {args.epochs} epochs."
        ),
        flush=True
    )

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    command = [
        str(python),
        str(ROOT / "research" / "exp_indobert.py"),
        str(args.epochs),
        "rcnn",
        "--checkpoint",
        str(checkpoint),
        "--batch-size",
        str(args.batch_size)
    ]
    if args.resume_from:
        command.extend(["--resume-from", str(resume_from)])
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=str(ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
