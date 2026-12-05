#!/usr/bin/env python
"""
One-time setup for SYNCRA's storage services: PostgreSQL and Garage.

    python scripts/setup_storage.py [--capacity 100G]

What it does (each step is skipped when already done, so it is safe to rerun):

1. Creates .env with default settings if it does not exist.
2. Creates deploy/garage/garage.toml from the template with random secrets.
3. Starts the PostgreSQL and Garage containers (docker compose up -d).
4. Gives the Garage node a storage role, creates the bucket and an access key,
   and writes the key into .env.

Requires Docker Desktop (Windows/macOS) or Docker Engine (Linux) to be running.
Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
GARAGE_TEMPLATE = ROOT / "deploy" / "garage" / "garage.toml.template"
GARAGE_CONFIG = ROOT / "deploy" / "garage" / "garage.toml"
KEY_NAME = "syncra-app"

DEFAULT_ENV = """\
# SYNCRA settings. Created by scripts/setup_storage.py.

# STT Model Configuration
STT_MODEL=base
DEVICE=cpu
WHISPER_MODEL=base
PARAKEET_MODEL=nvidia/parakeet-tdt-0.6b-v3

# TTS Model Configuration
TTS_MODEL=Supertone/supertonic-3

# Application settings
MAX_FILE_SIZE=52428800

# Server settings. 127.0.0.1 accepts connections from this computer only.
# The API has no login; use 0.0.0.0 only on a network you trust.
HOST=127.0.0.1
PORT=8000
DEBUG=true

# --- Archive records: PostgreSQL (docker-compose.yml) ---
POSTGRES_USER=syncra
POSTGRES_PASSWORD={postgres_password}
POSTGRES_DB=syncra
POSTGRES_PORT=5432
DATABASE_URL=postgresql+psycopg://syncra:{postgres_password}@localhost:5432/syncra

# --- Media files: Garage, S3-compatible (docker-compose.yml) ---
STORAGE_BACKEND=s3
S3_ENDPOINT_URL=http://localhost:3900
S3_REGION=garage
S3_BUCKET=syncra
S3_ACCESS_KEY_ID=
S3_SECRET_ACCESS_KEY=

# --- Offline mode without Docker (uncomment to use instead) ---
# DATABASE_URL=sqlite:///./uploads/syncra.db
# STORAGE_BACKEND=local
# LOCAL_STORAGE_DIR=./uploads/storage

# Optional: where per-job scratch folders go (defaults to the system temp dir)
# WORK_DIR=
"""


class SetupError(RuntimeError):
    """A setup step failed with a message for the user."""


def run(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    if check and result.returncode != 0:
        raise SetupError(
            f"Command failed: {' '.join(args)}\n{result.stderr.strip() or result.stdout.strip()}"
        )
    return result


def garage(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run(["docker", "compose", "exec", "-T", "garage", "/garage", *args], check=check)


def read_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


def set_env_values(updates: dict[str, str]) -> None:
    """Replace existing KEY=value lines in .env, or append missing ones."""
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    remaining = dict(updates)
    for index, line in enumerate(lines):
        if "=" in line and not line.lstrip().startswith("#"):
            key = line.split("=", 1)[0].strip()
            if key in remaining:
                lines[index] = f"{key}={remaining.pop(key)}"
    lines.extend(f"{key}={value}" for key, value in remaining.items())
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_docker() -> None:
    if run(["docker", "info"], check=False).returncode != 0:
        raise SetupError("Docker is not running. Start Docker Desktop, then run this script again.")


def ensure_env() -> None:
    if ENV_PATH.exists():
        print("- .env already exists, keeping it")
        return
    ENV_PATH.write_text(
        DEFAULT_ENV.format(postgres_password=secrets.token_urlsafe(18)), encoding="utf-8"
    )
    print("- Created .env with a random PostgreSQL password")


def ensure_garage_config() -> None:
    if GARAGE_CONFIG.exists():
        print("- deploy/garage/garage.toml already exists, keeping it")
        return
    config = (
        GARAGE_TEMPLATE.read_text(encoding="utf-8")
        .replace("__RPC_SECRET__", secrets.token_hex(32))
        .replace("__ADMIN_TOKEN__", secrets.token_urlsafe(32))
        .replace("__METRICS_TOKEN__", secrets.token_urlsafe(32))
    )
    GARAGE_CONFIG.write_text(config, encoding="utf-8")
    print("- Created deploy/garage/garage.toml with random secrets")


def start_containers() -> None:
    print("- Starting containers (first run downloads the images)...")
    run(["docker", "compose", "up", "-d"])


def wait_until(check, what: str, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            print(f"- {what} is ready")
            return
        time.sleep(2)
    raise SetupError(f"{what} did not become ready within {int(timeout)} seconds")


def node_id() -> str:
    result = garage("node", "id", "-q", check=False)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip().split("@")[0]
    status = garage("status").stdout
    match = re.search(r"^([0-9a-f]{16,64})\s", status, re.MULTILINE)
    if not match:
        raise SetupError(f"Could not find the Garage node id in:\n{status}")
    return match.group(1)


def ensure_layout(capacity: str) -> None:
    show = garage("layout", "show", check=False).stdout
    match = re.search(r"layout version:\s*(\d+)", show, re.IGNORECASE)
    version = int(match.group(1)) if match else 0
    if version > 0:
        print(f"- Garage layout already applied (version {version})")
        return
    node = node_id()
    garage("layout", "assign", "-z", "dc1", "-c", capacity, node)
    garage("layout", "apply", "--version", str(version + 1))
    print(f"- Assigned {capacity} of storage to Garage node {node[:16]}")


def ensure_bucket(bucket: str) -> None:
    if garage("bucket", "info", bucket, check=False).returncode == 0:
        print(f"- Bucket '{bucket}' already exists")
        return
    garage("bucket", "create", bucket)
    print(f"- Created bucket '{bucket}'")


def ensure_key(bucket: str) -> None:
    env = read_env()
    key_id = env.get("S3_ACCESS_KEY_ID", "")
    if key_id and env.get("S3_SECRET_ACCESS_KEY") and garage(
        "key", "info", key_id, check=False
    ).returncode == 0:
        print(f"- Access key {key_id} from .env is valid")
    else:
        output = garage("key", "create", KEY_NAME).stdout
        id_match = re.search(r"Key ID:\s*(\S+)", output)
        secret_match = re.search(r"Secret key:\s*(\S+)", output)
        if not id_match or not secret_match:
            raise SetupError(
                "Created a Garage key but could not read it. Copy the Key ID and "
                f"Secret key into .env by hand:\n{output}"
            )
        key_id = id_match.group(1)
        set_env_values(
            {"S3_ACCESS_KEY_ID": key_id, "S3_SECRET_ACCESS_KEY": secret_match.group(1)}
        )
        print(f"- Created access key {key_id} and saved it to .env")

    garage("bucket", "allow", "--read", "--write", "--owner", bucket, "--key", key_id)
    print(f"- Key {key_id} can read and write bucket '{bucket}'")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--capacity",
        default="100G",
        help="Disk space Garage may use, e.g. 50G or 1T (default: 100G)",
    )
    args = parser.parse_args()

    try:
        ensure_docker()
        ensure_env()
        ensure_garage_config()
        start_containers()

        env = read_env()
        user = env.get("POSTGRES_USER", "syncra")
        wait_until(
            lambda: run(
                ["docker", "compose", "exec", "-T", "postgres", "pg_isready", "-U", user],
                check=False,
            ).returncode == 0,
            "PostgreSQL",
        )
        wait_until(lambda: garage("status", check=False).returncode == 0, "Garage")

        bucket = env.get("S3_BUCKET", "syncra")
        ensure_layout(args.capacity)
        ensure_bucket(bucket)
        ensure_key(bucket)
    except SetupError as exc:
        print(f"\nSetup stopped: {exc}", file=sys.stderr)
        return 1

    print(
        "\nDone. Next steps:\n"
        "  1. Copy your existing archive:  python scripts/migrate_legacy_archive.py\n"
        "  2. Start the API:               python -m app.main\n"
        "  3. Check http://localhost:8000/health shows database and storage as true."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
