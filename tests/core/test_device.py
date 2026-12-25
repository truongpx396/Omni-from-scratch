"""Device capabilities: bf16 counts as fast only on GPUs with native support (Ampere or newer)."""

from types import SimpleNamespace

import pytest
import torch

from omni.core.device import capabilities
from omni.train.precision import fast_bf16


@pytest.fixture
def fake_gpu(monkeypatch):
    """Pretend a CUDA GPU of a given compute capability is present (emulated bf16 'works')."""

    def install(major, minor, name):
        props = SimpleNamespace(name=name, total_memory=16e9)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (major, minor))
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)

    return install


@pytest.mark.parametrize(
    ("major", "minor", "name", "fast"),
    [
        (7, 5, "Tesla T4", False),
        (6, 0, "Tesla P100", False),
        (8, 0, "A100", True),
        (8, 9, "RTX 4090", True),
        (9, 0, "H100", True),
    ],
)
def test_bf16_is_fast_only_from_compute_capability_8(fake_gpu, major, minor, name, fast):
    fake_gpu(major, minor, name)
    assert capabilities(torch.device("cuda")).bf16 is fast
    assert fast_bf16("cuda") is fast


def test_bf16_is_never_fast_on_a_cpu():
    assert fast_bf16("cpu") is False
