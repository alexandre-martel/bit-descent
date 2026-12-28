import pytest
import torch

from bitdescent.modeling import get_device


def test_get_device_explicit_cpu():
    assert get_device("cpu") == torch.device("cpu")


def test_get_device_default_prefers_mps_when_available(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert get_device() == torch.device("mps")


def test_get_device_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        get_device("cuda")
