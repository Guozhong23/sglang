import gc
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch.nn.parameter import Parameter

from sglang.srt.hardware_backend.npu import host_mapped_embedding as host_mapped


class _FakeACLRuntime:
    def __init__(self):
        self.register_args = None
        self.unregister_args = []
        self.free_args = []
        self.lookup_results = []
        self.register_result = (0x9000, 0)
        self.unregister_result = 0

    def malloc_host(self, size):
        raise AssertionError("host memory must be allocated by PyTorch")

    def host_get_device_pointer(self, pointer, flag):
        assert flag == 0
        return self.lookup_results.pop(0) if self.lookup_results else (0, 1)

    def host_register(self, pointer, size, register_type):
        self.register_args = (pointer, size, register_type)
        return self.register_result

    def host_unregister(self, pointer):
        self.unregister_args.append(pointer)
        return self.unregister_result

    def free_host(self, pointer):
        self.free_args.append(pointer)
        return 0


def test_alignment_and_contiguous_strides():
    assert host_mapped._align_up(0x1000, 4096) == 0x1000
    assert host_mapped._align_up(0x1003, 4096) == 0x2000
    assert host_mapped._contiguous_strides(()) == ()
    assert host_mapped._contiguous_strides((3,)) == (1,)
    assert host_mapped._contiguous_strides((2, 3, 5)) == (15, 5, 1)


@pytest.fixture
def allocation_env(monkeypatch):
    fake_runtime = _FakeACLRuntime()
    fake_acl = SimpleNamespace(rt=fake_runtime)
    page = host_mapped._HOST_PAGE_SIZE
    cpu_storage = SimpleNamespace(data_ptr=lambda: page + 64, nbytes=lambda: 12)
    cpu_view = SimpleNamespace(
        data_ptr=lambda: page + 64,
        untyped_storage=lambda: cpu_storage,
        is_pinned=lambda: True,
    )
    real_empty = torch.empty
    active_devices = []
    synchronized_devices = []

    def fake_empty(shape, **kwargs):
        if kwargs.get("pin_memory"):
            assert tuple(shape) == (2, 3)
            assert kwargs["device"] == "cpu"
            assert kwargs["dtype"] == torch.float16
            assert active_devices[-1] == 2
            return cpu_view
        return real_empty(shape, **kwargs)

    @contextmanager
    def device(device_id):
        active_devices.append(device_id)
        try:
            yield
        finally:
            active_devices.pop()

    def fake_storage(pointer, device, nbytes):
        assert device == "npu:2"  # No external CPU storage is constructed.
        return SimpleNamespace(pointer=pointer, device=device, nbytes=nbytes)

    def fake_tensor(storage, shape, dtype, device):
        return SimpleNamespace(
            storage=storage,
            shape=tuple(shape),
            dtype=dtype,
            device=device,
        )

    monkeypatch.setattr(host_mapped, "_load_acl", lambda: fake_acl)
    monkeypatch.setattr(host_mapped, "_storage_from_pointer", fake_storage)
    monkeypatch.setattr(host_mapped, "_tensor_from_storage", fake_tensor)
    monkeypatch.setattr(host_mapped, "_npu_device", lambda device_id: f"npu:{device_id}")
    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            device=device,
            synchronize=lambda: synchronized_devices.append(active_devices[-1]),
        ),
        raising=False,
    )
    retained = []
    monkeypatch.setattr(host_mapped, "_UNRELEASED_HOST_TENSORS", retained)
    return SimpleNamespace(
        runtime=fake_runtime,
        cpu_view=cpu_view,
        synchronized_devices=synchronized_devices,
        retained=retained,
    )


@pytest.mark.parametrize("mapping_source", ["new", "existing", "register_race"])
def test_pinned_allocation_mapping_ownership(allocation_env, mapping_source):
    env = allocation_env
    if mapping_source == "existing":
        env.runtime.lookup_results = [(0x9000, 0)]
    elif mapping_source == "register_race":
        env.runtime.lookup_results = [(0, 1), (0x9000, 0)]
        env.runtime.register_result = (0, 1)

    allocation = host_mapped._allocate_without_probe((2, 3), torch.float16, 2)
    page = host_mapped._HOST_PAGE_SIZE

    assert allocation.cpu_view is env.cpu_view
    assert allocation.host_ptr == page + 64
    assert allocation.dev_ptr == 0x9040
    assert allocation.npu_storage.pointer == allocation.dev_ptr
    assert allocation.tensor_bytes == 12
    assert allocation.allocated_bytes == 12
    assert allocation.owns_registration == (mapping_source == "new")
    assert env.runtime.register_args == (
        None if mapping_source == "existing" else (page, page, 0)
    )

    allocation.close()
    allocation.close(synchronize=False)
    assert env.synchronized_devices == [2]
    assert env.runtime.unregister_args == ([page] if mapping_source == "new" else [])
    assert env.runtime.free_args == []
    assert allocation.cpu_view is None
    assert allocation.cpu_storage is None
    assert allocation.npu_view is None
    assert allocation.closed


@pytest.mark.parametrize("register_ret", [0, 7])
def test_failed_registration_does_not_construct_alias(allocation_env, register_ret):
    env = allocation_env
    env.runtime.register_result = (0, register_ret)
    with pytest.raises(RuntimeError, match="acl.rt.host_register"):
        host_mapped._allocate_without_probe((2, 3), torch.float16, 2)
    assert env.runtime.unregister_args == []
    assert env.runtime.free_args == []


@pytest.mark.parametrize("unregister_ret", [0, 7])
def test_alias_failure_cleans_up_mapping(monkeypatch, allocation_env, unregister_ret):
    env = allocation_env
    env.runtime.unregister_result = unregister_ret

    def fail_storage(*args):
        raise RuntimeError("cannot wrap mapped pointer")

    monkeypatch.setattr(host_mapped, "_storage_from_pointer", fail_storage)
    with pytest.raises(RuntimeError, match="cannot wrap mapped pointer"):
        host_mapped._allocate_without_probe((2, 3), torch.float16, 2)
    assert env.runtime.unregister_args == [host_mapped._HOST_PAGE_SIZE]
    assert env.runtime.free_args == []
    assert env.retained == ([env.cpu_view] if unregister_ret else [])


def test_failed_close_keeps_pinned_storage(allocation_env):
    env = allocation_env
    allocation = host_mapped._allocate_without_probe((2, 3), torch.float16, 2)
    env.runtime.unregister_result = 7
    with pytest.raises(RuntimeError, match="acl.rt.host_unregister"):
        allocation.close()
    assert not allocation.closed
    assert allocation.cpu_view is env.cpu_view
    del allocation
    gc.collect()
    assert env.retained == [env.cpu_view]
    assert env.runtime.free_args == []


def test_vocab_loader_writes_host_alias_after_tp_slice():
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    target = torch.full((4, 3), -1, dtype=torch.float16, device="cpu")
    npu_placeholder = Parameter(
        torch.full((4, 3), 99, dtype=torch.float16, device="cpu")
    )
    npu_placeholder.output_dim = 0
    npu_placeholder._host_mapped_npu_allocation = SimpleNamespace(cpu_view=target)

    layer = SimpleNamespace(
        tp_size=2,
        use_presharded_weights=False,
        org_vocab_size=6,
        shard_indices=SimpleNamespace(
            org_vocab_start_index=3,
            org_vocab_end_index=6,
        ),
    )
    checkpoint = torch.arange(18, dtype=torch.float16, device="cpu").reshape(6, 3)

    VocabParallelEmbedding.weight_loader(layer, npu_placeholder, checkpoint)

    torch.testing.assert_close(target[:3], checkpoint[3:6], rtol=0, atol=0)
    assert torch.count_nonzero(target[3]).item() == 0
    # The mapped NPU Parameter must not be the target of copy_/fill_.
    assert torch.all(npu_placeholder == 99)
