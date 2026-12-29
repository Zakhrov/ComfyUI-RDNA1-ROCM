from types import SimpleNamespace
from unittest.mock import Mock, call

import comfy.model_management as model_management
from comfy.cli_args import parser


class NPUDevice:
    type = "npu"


class FakeStream:
    def __init__(self):
        self.waited_for = None

    def wait_stream(self, stream):
        self.waited_for = stream


def test_npu_current_stream(monkeypatch):
    device = NPUDevice()
    current_stream = object()
    npu = Mock()
    npu.current_stream.return_value = current_stream
    monkeypatch.setattr(model_management.torch, "npu", npu, raising=False)

    assert model_management.is_device_npu(device)
    assert model_management.current_stream(device) is current_stream
    npu.current_stream.assert_called_once_with(device)


def test_npu_offload_streams(monkeypatch):
    device = NPUDevice()
    current_stream = object()
    first_stream = FakeStream()
    second_stream = FakeStream()
    stream_context = object()
    npu = Mock()
    npu.current_stream.return_value = current_stream
    npu.Stream.side_effect = [first_stream, second_stream]
    npu.stream = stream_context

    monkeypatch.setattr(model_management.torch, "npu", npu, raising=False)
    monkeypatch.setattr(model_management.torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(model_management, "NUM_STREAMS", 2)
    monkeypatch.setattr(model_management, "STREAMS", {})
    monkeypatch.setattr(model_management, "stream_counters", {})

    assert model_management.get_offload_stream(device) is first_stream
    assert model_management.get_offload_stream(device) is second_stream
    assert model_management.get_offload_stream(device) is first_stream
    assert model_management.STREAMS[device] == [first_stream, second_stream]
    assert first_stream.as_context is stream_context
    assert second_stream.as_context is stream_context
    assert first_stream.waited_for is current_stream
    assert second_stream.waited_for is current_stream
    assert model_management.stream_counters[device] == 0
    assert npu.Stream.call_count == 2
    assert npu.Stream.call_args_list == [
        call(device=device, priority=0),
        call(device=device, priority=0),
    ]


def test_npu_offload_streams_disabled(monkeypatch):
    npu = Mock()
    monkeypatch.setattr(model_management.torch, "npu", npu, raising=False)
    monkeypatch.setattr(model_management, "NUM_STREAMS", 0)

    assert model_management.get_offload_stream(NPUDevice()) is None
    npu.Stream.assert_not_called()


def test_npu_synchronize(monkeypatch):
    npu = Mock()
    monkeypatch.setattr(model_management.torch, "npu", npu, raising=False)
    monkeypatch.setattr(model_management, "cpu_mode", lambda: False)
    monkeypatch.setattr(model_management, "is_intel_xpu", lambda: False)
    monkeypatch.setattr(model_management, "is_ascend_npu", lambda: True)

    model_management.synchronize()

    npu.synchronize.assert_called_once_with()


def test_smartshift_cli():
    assert parser.parse_args(["--smartshift"]).smartshift is True
    assert parser.parse_args([]).smartshift is False


def test_smartshift_ttm_paths_discrete_and_apu(monkeypatch, tmp_path):
    discrete = tmp_path / "discrete"
    apu = tmp_path / "apu"
    discrete.mkdir()
    apu.mkdir()
    cards = {
        (0, 3, 0): str(discrete),
        (0, 8, 0): str(apu),
    }

    def fake_props(idx):
        if idx == 0:
            return SimpleNamespace(pci_domain_id=0, pci_bus_id=3, pci_device_id=0, is_integrated=0)
        return SimpleNamespace(pci_domain_id=0, pci_bus_id=8, pci_device_id=0, is_integrated=1)

    monkeypatch.setattr(model_management, "_smartshift_drm_mem", {})
    monkeypatch.setattr(model_management.torch.cuda, "get_device_properties", fake_props)
    monkeypatch.setattr(model_management, "_drm_card_device_dir", lambda domain, bus, device: cards[(domain, bus, device)])

    assert model_management._smartshift_ttm_paths(0) == (
        str(discrete / "mem_info_vram_used"),
        str(discrete / "mem_info_vram_total"),
    )
    assert model_management._smartshift_ttm_paths(1) == (
        str(apu / "mem_info_gtt_used"),
        str(apu / "mem_info_gtt_total"),
    )


def test_smartshift_mem_info_uses_ttm(monkeypatch, tmp_path):
    used = tmp_path / "mem_info_vram_used"
    total = tmp_path / "mem_info_vram_total"
    used.write_text("100\n")
    total.write_text("1000\n")
    monkeypatch.setattr(model_management.args, "smartshift", True)
    monkeypatch.setattr(model_management, "_smartshift_ttm_paths", lambda dev: (str(used), str(total)))
    monkeypatch.setattr(model_management.torch.cuda, "mem_get_info", lambda dev: (_ for _ in ()).throw(AssertionError("HIP mem_get_info")))

    assert model_management._cuda_device_mem_info(0) == (900, 1000)


def test_smartshift_yield_idles_after_burst(monkeypatch):
    sleeps = []
    syncs = []
    monkeypatch.setattr(model_management.args, "smartshift", True)
    monkeypatch.setattr(model_management, "cpu_mode", lambda: False)
    monkeypatch.setattr(model_management.torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(model_management.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(model_management, "synchronize", lambda: syncs.append(True))
    monkeypatch.setattr(model_management.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(model_management, "_smartshift_burst_start", 0.0)

    times = iter([10.0, 10.05, 10.20, 10.21])
    monkeypatch.setattr(model_management.time, "monotonic", lambda: next(times))

    model_management.smartshift_yield()
    model_management.smartshift_yield()
    model_management.smartshift_yield()

    assert syncs == [True]
    assert sleeps == [model_management._SMARTSHIFT_IDLE_S]


def test_smartshift_yield_off_by_default(monkeypatch):
    monkeypatch.setattr(model_management.args, "smartshift", False)
    monkeypatch.setattr(model_management, "synchronize", lambda: (_ for _ in ()).throw(AssertionError("sync")))
    model_management.smartshift_yield()
