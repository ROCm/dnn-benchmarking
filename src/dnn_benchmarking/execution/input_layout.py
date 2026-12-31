from dataclasses import dataclass
from math import prod

import numpy as np

from ..graph.tensor_info import TensorInfo


@dataclass(frozen=True)
class FillRegion:
    count: int
    destination: int = 0
    index: int = 0
    axes: tuple[tuple[int, int, int], ...] = ()

    def offsets(self, linear: np.ndarray):
        if not self.axes:
            return self.destination + linear, self.index + linear
        dst = np.full_like(linear, self.destination)
        src = np.full_like(linear, self.index)
        for extent, stride, index_stride in self.axes:
            coord = linear % extent
            linear = linear // extent
            dst += coord * stride
            src += coord * index_stride
        return dst, src


def packed_strides(dims):
    stride = 1
    result = []
    for dim in reversed(dims):
        result.append(stride)
        stride *= dim
    return result[::-1]


def _region(dims, strides, source, *, destination=0, index=0):
    axes = []
    for extent, stride, src in sorted(zip(dims, strides, source), key=lambda a: a[1]):
        if extent <= 1 or not stride:
            continue
        if axes:
            n, d, s = axes[-1]
            if n * d == stride and n * s == src:
                axes[-1] = (n * extent, d, s)
                continue
        axes.append((extent, stride, src))
    count = prod(extent for extent, _, _ in axes)
    if not axes or (len(axes) == 1 and axes[0][1:] == (1, 1)):
        axes = ()
    return FillRegion(count, destination, index, tuple(axes))


def _overlap(dims, strides):
    end = 1
    for stride, extent in sorted(zip(strides, dims)):
        if stride and extent > 1:
            if stride < end:
                return True
            end += (extent - 1) * stride
    return False


def _span(dims, strides):
    return 1 + sum((n - 1) * s for n, s in zip(dims, strides))


def fill_regions(info: TensorInfo, *, logical=False):
    dims = info.dims
    if not info.num_elements:
        return
    packed = packed_strides(dims)
    strides = info.strides or packed
    source = [s if d else 0 for s, d in zip(packed, strides)]
    ragged = info.varlen if info.is_ragged else None
    if ragged is not None:
        source[0] = packed[0]
        max_length = max(ragged.lengths, default=0)
        inner_overlap = _overlap((dims[1], max_length, dims[3]), strides[1:])
        if logical and inner_overlap:
            target = info.logical_strides
            for b, start in enumerate(ragged.starts):
                yield _region(
                    dims[1:],
                    target[1:],
                    strides[1:],
                    destination=b * target[0],
                    index=start,
                ), False
            return
        if not logical:
            storage = info.storage_elements
            if inner_overlap:
                yield FillRegion(storage), False
                return
            regions = []
            end = 0
            disjoint = True
            for b, (start, length) in enumerate(zip(ragged.starts, ragged.lengths)):
                if not length:
                    continue
                live = (dims[1], length, dims[3])
                region = _region(
                    live,
                    strides[1:],
                    source[1:],
                    destination=start,
                    index=b * packed[0],
                )
                disjoint &= start >= end and region.count == _span(live, strides[1:])
                end = start + region.count
                regions.append(region)
            if not disjoint:
                yield FillRegion(storage), False
                for region in regions:
                    yield region, False
                return
            end = 0
            for region in regions:
                if region.destination > end:
                    yield FillRegion(region.destination - end, end, end), False
                yield region, False
                end = region.destination + region.count
            if end < storage:
                yield FillRegion(storage - end, end, end), False
            return
    target = (info.logical_strides or packed) if logical else strides
    if ragged is None and _overlap(dims, strides):
        yield FillRegion(_span(dims, strides)), False
        return
    region = _region(dims, target, source)
    storage = _span(dims, target)
    if region.count < storage:
        yield FillRegion(storage), True
    yield region, False


def logical_indices(info: TensorInfo, linear: np.ndarray):
    packed = packed_strides(info.dims)
    strides = info.strides or packed
    if not info.dims:
        return linear
    ragged = info.varlen if info.is_ragged else None
    if ragged is None:
        overlap = _overlap(info.dims, strides)
    else:
        overlap = _overlap(
            (info.dims[1], max(ragged.lengths, default=0), info.dims[3]), strides[1:]
        )
    if (all(strides) or (ragged is not None and all(strides[1:]))) and not overlap:
        return linear
    result = np.zeros_like(linear)
    for axis, (extent, stride, step) in enumerate(zip(info.dims, strides, packed)):
        coord = (linear // step) % extent
        if ragged is not None and axis == 0:
            if overlap:
                starts = np.asarray(ragged.starts, dtype=np.uint64)
                result += starts[coord]
            else:
                result += coord * step
        elif stride:
            result += coord * (stride if overlap else step)
    return result
