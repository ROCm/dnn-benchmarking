import numpy as np
import torch

from .pytorch_buffer_manager import PyTorchCudaBufferManager, host_numpy


def _batch_views(info, storage):
    for batch, (start, length) in enumerate(
        zip(info.varlen.starts, info.varlen.lengths, strict=True)
    ):
        if length:
            yield batch, storage.as_strided(
                (info.dims[1], length, info.dims[3]), info.strides[1:], start
            )


def _packed_geometry(info):
    dims = tuple(info.dims)
    batches, heads, rows, width = dims
    single_span = 1 + sum(
        (dim - 1) * stride
        for dim, stride in zip(info.dims[1:], info.strides[1:], strict=True)
    )
    size = info.storage_elements
    if width == info.strides[2] == 1:
        size = max(size, heads * info.strides[1])
    extra = max(0, size - single_span)
    if batches > 1:
        batch_stride = -(-extra // (batches - 1))
        return (
            dims,
            (batch_stride, *info.strides[1:]),
            (single_span + (batches - 1) * batch_stride),
        )
    token_stride = info.strides[2]
    extra_rows = -(-extra // token_stride)
    return (
        (batches, heads, rows + extra_rows, width),
        (0, *info.strides[1:]),
        (single_span + extra_rows * token_stride),
    )


def packed_storage_bytes(info):
    if not info.is_ragged:
        return info.size_bytes
    return _packed_geometry(info)[2] * info.element_size


class CudnnPackedBufferManager(PyTorchCudaBufferManager):
    _logical_storage = False

    def __init__(self, tensor_infos, device="cuda:0"):
        super().__init__(tensor_infos, device)
        self._ragged = {info.uid: info for info in tensor_infos if info.is_ragged}

    def _allocate_tensor(self, info, dtype):
        if not info.is_ragged:
            return super()._allocate_tensor(info, dtype)
        _, _, size = _packed_geometry(info)
        return torch.zeros(size, dtype=dtype, device=self._device)

    def _copy_logical_input(self, info, tensor, source):
        if not info.is_ragged:
            return super()._copy_logical_input(info, tensor, source)
        source = source.broadcast_to(info.dims)
        tensor.zero_()
        for batch, view in _batch_views(info, tensor):
            view.copy_(source[batch, :, : view.size(1), :])

    def get_tensors(self):
        return {
            uid: (
                tensor.as_strided(*_packed_geometry(info)[:2])
                if (info := self._ragged.get(uid)) is not None
                else tensor
            )
            for uid, tensor in self._tensors.items()
        }

    def get_output_tensor(self, uid):
        storage = self._tensors.get(uid)
        if storage is None or (info := self._ragged.get(uid)) is None:
            return storage
        logical = torch.zeros(info.dims, dtype=storage.dtype, device=storage.device)
        for batch, view in _batch_views(info, storage):
            logical[batch, :, : view.size(1), :].copy_(view)
        return logical

    def get_output_data(self, uid):
        if uid not in self._ragged:
            return super().get_output_data(uid)
        storage = self._tensors.get(uid)
        if storage is None:
            return None
        info = self._ragged[uid]
        logical = np.zeros(info.dims, dtype=info.dtype.numpy)
        for batch, view in _batch_views(info, storage):
            logical[batch, :, : view.size(1), :] = host_numpy(view)
        return logical
