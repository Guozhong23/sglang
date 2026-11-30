"""Host-backed NPU tensors for the large WeLMv4 embedding tables.

The allocation has two aliases over the same physical host memory:

* ``cpu_view`` owns PyTorch-managed pinned host storage and is the only view
  used while loading or inspecting weights.
* ``npu_view`` uses the device pointer returned by ``acl.rt.host_register`` and
  is read by NPU embedding kernels.

CANN explicitly forbids memory-copy operations on the mapped device pointer,
so callers must never load a checkpoint through ``npu_view.copy_``.  Keeping
the two views in one owner also makes the register/unregister lifetime explicit.
"""

from __future__ import annotations

import logging
import math
import mmap
import threading
from typing import Any, Sequence

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_HOST_PAGE_SIZE = mmap.PAGESIZE
# aclrtHostRegisterType and the similarly named V2 flags intentionally use
# different values.  This is ACL_HOST_REGISTER_MAPPED for host_register, not
# ACL_HOST_REG_MAPPED (0x2) for host_register_v2.
_ACL_HOST_REGISTER_MAPPED = 0

_PROBE_LOCK = threading.Lock()
_PROBED_CONFIGS: set[tuple[int, torch.dtype]] = set()
# A failed synchronization/unregister must not return still-mapped memory to
# the pinned allocator for reuse. Retain it until process exit in that case.
_UNRELEASED_HOST_TENSORS: list[torch.Tensor] = []


def _synchronize_npu(device_id: int) -> None:
    with torch.npu.device(device_id):
        torch.npu.synchronize()


def _load_acl():
    try:
        import acl
    except ImportError as exc:  # pragma: no cover - exercised on an NPU host
        raise RuntimeError(
            "NPU host-backed WeLMv4 embeddings require the pyACL `acl` module "
            "from the active CANN installation."
        ) from exc
    return acl


def _check_acl(ret: int, operation: str) -> None:
    if int(ret) != 0:
        raise RuntimeError(f"{operation} failed with ACL error code {int(ret)}")


def _get_device_pointer(runtime: Any, host_ptr: int) -> int:
    getter = getattr(runtime, "host_get_device_pointer", None)
    if getter is None:
        return 0
    pointer, ret = getter(host_ptr, 0)
    return int(pointer) if int(ret) == 0 and pointer else 0


def _align_up(value: int, alignment: int = _HOST_PAGE_SIZE) -> int:
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    return (value + alignment - 1) & -alignment


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    shape = tuple(int(dim) for dim in shape)
    if not shape:
        return ()
    strides = [0] * len(shape)
    strides[-1] = 1
    for index in range(len(shape) - 2, -1, -1):
        strides[index] = strides[index + 1] * shape[index + 1]
    return tuple(strides)


def _tensor_nbytes(shape: Sequence[int], dtype: torch.dtype) -> int:
    shape = tuple(int(dim) for dim in shape)
    if any(dim < 0 for dim in shape):
        raise ValueError(f"negative tensor dimension in {shape}")
    numel = math.prod(shape)
    if numel == 0:
        raise ValueError("NPU host-backed embedding tensors must be non-empty")
    return numel * torch.empty((), dtype=dtype, device="cpu").element_size()


def _storage_from_pointer(pointer: int, device: torch.device, nbytes: int):
    constructor = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    if constructor is None:
        raise RuntimeError(
            "This PyTorch build does not expose "
            "torch._C._construct_storage_from_data_pointer."
        )
    return constructor(pointer, device, nbytes)


def _npu_device(device_id: int) -> torch.device:
    return torch.device("npu", int(device_id))


def _tensor_from_storage(
    storage: Any,
    shape: Sequence[int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    shape = tuple(int(dim) for dim in shape)
    return torch.empty(0, dtype=dtype, device=device).set_(
        storage,
        0,
        shape,
        _contiguous_strides(shape),
    )


class HostMappedNPUAllocation:
    """Keep pinned host storage alive for its mapped NPU tensor alias."""

    def __init__(
        self,
        *,
        acl_module: Any,
        host_base_ptr: int,
        host_ptr: int,
        registration_ptr: int,
        registered_bytes: int,
        owns_registration: bool,
        dev_ptr: int,
        allocated_bytes: int,
        tensor_bytes: int,
        device_id: int,
        cpu_storage: Any,
        npu_storage: Any,
        cpu_view: torch.Tensor,
        npu_view: torch.Tensor,
    ) -> None:
        self._acl = acl_module
        self.host_base_ptr = int(host_base_ptr)
        self.host_ptr = int(host_ptr)
        self.registration_ptr = int(registration_ptr)
        self.registered_bytes = int(registered_bytes)
        self.owns_registration = owns_registration
        self.dev_ptr = int(dev_ptr)
        self.allocated_bytes = int(allocated_bytes)
        self.tensor_bytes = int(tensor_bytes)
        self.device_id = int(device_id)
        self.cpu_storage = cpu_storage
        self.npu_storage = npu_storage
        self.cpu_view = cpu_view
        self.npu_view = npu_view
        self.registered = True
        self.freed = False
        self.closed = False

    def close(self, *, synchronize: bool = True) -> None:
        if self.closed:
            return
        if synchronize:
            _synchronize_npu(self.device_id)

        if self.registered and self.owns_registration:
            with torch.npu.device(self.device_id):
                ret = self._acl.rt.host_unregister(self.registration_ptr)
            _check_acl(ret, "acl.rt.host_unregister")
        self.registered = False
        # Only PyTorch may release this allocation. Drop the aliases after the
        # device is finished and our mapping has been removed.
        self.npu_view = None
        self.npu_storage = None
        self.cpu_view = None
        self.cpu_storage = None
        self.freed = True
        self.closed = True

    def __del__(self) -> None:
        if getattr(self, "closed", True):
            return
        try:
            self.close(synchronize=True)
        except Exception:
            _UNRELEASED_HOST_TENSORS.append(self.cpu_view)


def _best_effort_release_partial(
    acl_module: Any,
    cpu_view: torch.Tensor | None,
    registration_ptr: int | None,
    owns_registration: bool,
) -> None:
    if owns_registration and registration_ptr is not None:
        try:
            ret = acl_module.rt.host_unregister(registration_ptr)
            _check_acl(ret, "acl.rt.host_unregister")
        except Exception:
            _UNRELEASED_HOST_TENSORS.append(cpu_view)
            logger.exception(
                "Retaining pinned embedding storage after unregister failed"
            )


def _allocate_without_probe(
    shape: Sequence[int],
    dtype: torch.dtype,
    device_id: int,
) -> HostMappedNPUAllocation:
    acl_module = _load_acl()
    shape = tuple(int(dim) for dim in shape)
    tensor_bytes = _tensor_nbytes(shape, dtype)
    cpu_view = None
    registration_ptr = None
    owns_registration = False

    with torch.npu.device(device_id):
        try:
            cpu_view = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            if not cpu_view.is_pinned():
                raise RuntimeError("WeLM host-backed embedding storage must be pinned")
            cpu_storage = cpu_view.untyped_storage()
            host_base_ptr = int(cpu_storage.data_ptr())
            host_ptr = int(cpu_view.data_ptr())
            allocated_bytes = cpu_storage.nbytes()
            # Register the page span covering the storage, then account for
            # the tensor's offset when constructing its mapped NPU alias.
            registration_ptr = host_base_ptr - host_base_ptr % _HOST_PAGE_SIZE
            registered_bytes = _align_up(
                host_base_ptr - registration_ptr + allocated_bytes
            )
            dev_base_ptr = _get_device_pointer(acl_module.rt, registration_ptr)
            if not dev_base_ptr:
                dev_base_ptr, ret = acl_module.rt.host_register(
                    registration_ptr,
                    registered_bytes,
                    _ACL_HOST_REGISTER_MAPPED,
                )
                if int(ret) != 0 or not dev_base_ptr:
                    # A mapping may already exist; only unregister mappings
                    # successfully created by this allocation.
                    dev_base_ptr = _get_device_pointer(acl_module.rt, registration_ptr)
                    if not dev_base_ptr:
                        _check_acl(ret, "acl.rt.host_register")
                        raise RuntimeError(
                            "acl.rt.host_register returned a null device pointer"
                        )
                else:
                    owns_registration = True
            dev_ptr = int(dev_base_ptr) + host_ptr - registration_ptr

            npu_device = _npu_device(device_id)
            npu_storage = _storage_from_pointer(dev_ptr, npu_device, tensor_bytes)
            npu_view = _tensor_from_storage(npu_storage, shape, dtype, npu_device)

            return HostMappedNPUAllocation(
                acl_module=acl_module,
                host_base_ptr=host_base_ptr,
                host_ptr=host_ptr,
                registration_ptr=registration_ptr,
                registered_bytes=registered_bytes,
                owns_registration=owns_registration,
                dev_ptr=dev_ptr,
                allocated_bytes=allocated_bytes,
                tensor_bytes=tensor_bytes,
                device_id=device_id,
                cpu_storage=cpu_storage,
                npu_storage=npu_storage,
                cpu_view=cpu_view,
                npu_view=npu_view,
            )
        except Exception:
            _best_effort_release_partial(
                acl_module,
                cpu_view,
                registration_ptr,
                owns_registration,
            )
            raise


def _probe_host_mapped_embedding(dtype: torch.dtype, device_id: int) -> None:
    allocation = None
    probe_error = None
    try:
        allocation = _allocate_without_probe((8, 16), dtype, device_id)
        # SGLang sets PyTorch's default device to the worker device during
        # model initialization.  Keep the oracle explicitly on CPU instead of
        # relying on the process-wide default device.
        reference = torch.arange(
            8 * 16, dtype=torch.float32, device="cpu"
        ).reshape(8, 16)
        reference = (reference / 127.0).to(dtype=dtype)
        allocation.cpu_view.copy_(reference)

        ids_cpu = torch.tensor([0, 3, 7, 3], dtype=torch.long, device="cpu")
        ids_npu = ids_cpu.to(device=torch.device("npu", device_id))
        actual = F.embedding(ids_npu, allocation.npu_view)
        _synchronize_npu(device_id)
        expected = F.embedding(ids_cpu, reference)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

        if allocation.npu_view.data_ptr() != allocation.dev_ptr:
            raise RuntimeError(
                "the external NPU tensor does not retain the ACL mapped device pointer"
            )
        if allocation.cpu_view.data_ptr() != allocation.host_ptr:
            raise RuntimeError(
                "the CPU tensor does not retain the pinned host pointer"
            )
    except Exception as exc:
        probe_error = exc
    finally:
        if allocation is not None:
            try:
                allocation.close(synchronize=True)
            except Exception as exc:
                if probe_error is None:
                    probe_error = exc
                else:
                    logger.exception(
                        "Failed to release the temporary NPU host-backed "
                        "embedding probe allocation"
                    )

    if probe_error is not None:
        raise RuntimeError(
            "NPU host-backed WeLMv4 embedding probe failed. The active "
            "CANN/PyTorch/TorchNPU stack could not use an acl.rt.host_register "
            "address as an F.embedding weight; no silent HBM fallback was made."
        ) from probe_error


def ensure_host_mapped_embedding_supported(
    dtype: torch.dtype,
    device_id: int,
) -> None:
    """Run the external-storage embedding probe once per device and dtype."""

    key = (int(device_id), dtype)
    if key in _PROBED_CONFIGS:
        return
    with _PROBE_LOCK:
        if key in _PROBED_CONFIGS:
            return
        _probe_host_mapped_embedding(dtype, int(device_id))
        _PROBED_CONFIGS.add(key)
        logger.info(
            "Validated NPU host-backed embedding storage on npu:%d with dtype=%s",
            int(device_id),
            dtype,
        )


def allocate_host_mapped_npu_tensor(
    shape: Sequence[int],
    dtype: torch.dtype,
    device_id: int,
) -> HostMappedNPUAllocation:
    """Allocate a probed host-backed NPU tensor and its CPU loading alias."""

    ensure_host_mapped_embedding_supported(dtype, int(device_id))
    allocation = _allocate_without_probe(shape, dtype, int(device_id))
    logger.info(
        "Allocated PyTorch-pinned NPU host-backed embedding: device=npu:%d shape=%s "
        "dtype=%s tensor_bytes=%d host_ptr=%#x dev_ptr=%#x",
        int(device_id),
        tuple(int(dim) for dim in shape),
        dtype,
        allocation.tensor_bytes,
        allocation.host_ptr,
        allocation.dev_ptr,
    )
    return allocation


def get_host_mapped_cpu_view(tensor: torch.Tensor) -> torch.Tensor | None:
    allocation = getattr(tensor, "_host_mapped_npu_allocation", None)
    if allocation is None:
        return None
    if allocation.closed:
        raise RuntimeError("attempted to access a released host-backed NPU tensor")
    return allocation.cpu_view
