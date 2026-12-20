"""Starts the Streamlit app once per test session in test mode:
- DISPUTEDESK_FAKE_LLM=1: no API calls, deterministic agents (see src/fakes.py)
- DISPUTEDESK_ARTIFACTS: a temporary folder, so your real audit log and review queue are never touched
"""
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import expect

expect.set_options(timeout=30_000)  # Streamlit reruns the script on every action; give assertions time

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_app(tmp_path_factory, extra_env: dict):
    port = _free_port()
    env = {**os.environ, "DISPUTEDESK_ARTIFACTS": str(tmp_path_factory.mktemp("artifacts")), "HF_HUB_OFFLINE": "1",
           **extra_env}
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app/Home.py", "--server.port", str(port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if urllib.request.urlopen(f"{url}/_stcore/health", timeout=1).read() == b"ok":
                return proc, url
        except Exception:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("Streamlit did not start:\n" + proc.stdout.read().decode()[-2000:])


@pytest.fixture(scope="session")
def app_url(tmp_path_factory):
    """The app in test mode: offline, deterministic, no key needed."""
    proc, url = _start_app(tmp_path_factory, {"DISPUTEDESK_FAKE_LLM": "1", "GROQ_API_KEY": "test"})
    yield url
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture(scope="session")
def keyless_app_url(tmp_path_factory):
    """The app as a stranger sees it: real mode, no key on the server. Nothing here calls Groq."""
    proc, url = _start_app(tmp_path_factory, {"DISPUTEDESK_FAKE_LLM": "0", "GROQ_API_KEY": "",
                                              "DISPUTEDESK_USE_SERVER_KEY": "0"})
    yield url
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture
def page(page):
    page.set_viewport_size({"width": 1400, "height": 1000})
    page.set_default_timeout(60_000)
    return page
