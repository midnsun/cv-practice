"""Создать локальную среду и установить зависимости лабораторной."""
import os
from pathlib import Path
import subprocess
import venv

from detection.download_dataset import main as prepare_dataset


def main():
    root = Path(__file__).resolve().parent
    env = root / ".venv"
    venv.EnvBuilder(with_pip=True).create(env)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(python), "-m", "pip", "install", "-r",
                    str(root / "requirements.txt")], check=True)
    prepare_dataset()


if __name__ == "__main__":
    main()
