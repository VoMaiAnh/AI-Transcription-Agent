"""
The API has no login, so it must only listen on this computer unless the
owner opts in. It used to default to 0.0.0.0, which let anyone on the same
network read and delete the archive.
"""

import pytest

from app.config import Settings
from app.main import network_exposure_warning


def test_default_host_is_loopback(monkeypatch):
    monkeypatch.delenv("HOST", raising=False)

    assert Settings(_env_file=None).HOST == "127.0.0.1"


def test_host_can_be_opened_from_the_environment(monkeypatch):
    monkeypatch.setenv("HOST", "0.0.0.0")

    assert Settings(_env_file=None).HOST == "0.0.0.0"


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.1.1", "localhost", "::1"])
def test_loopback_hosts_need_no_warning(host):
    assert network_exposure_warning(host) is None


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20"])
def test_network_hosts_are_warned_about(host):
    warning = network_exposure_warning(host)

    assert warning is not None
    assert host in warning
    assert "no login" in warning
    assert "HOST=127.0.0.1" in warning
