import ctypes as ct
from collections import defaultdict
from contextlib import ExitStack

import numpy as np

from .input_layout import fill_regions
from .philox import DEVICE_SOURCE, INPUT_FILL_PREFIX
from .synthetic_driver import DriverUnavailable, open_driver


_IMAGES: dict[tuple[str, str, str], bytes] = {}
_BLOCK_THREADS = 256
_MAX_BLOCKS = 65535
_MAX_REGIONS = 4096
_REGION_WORDS = 9


# The fixed records match Region in philox.DEVICE_SOURCE. Axis triples follow.
def _metadata(batch):
    record_words = len(batch) * _REGION_WORDS
    words = np.empty(
        record_words + sum(3 * len(region.axes) for region, *_ in batch),
        dtype=np.uint64,
    )
    records = words[:record_words].reshape(-1, _REGION_WORDS)
    axes_at, blocks = record_words, 0
    for i, (region, dst, table, uid, mask) in enumerate(batch):
        blocks += (region.count + _BLOCK_THREADS - 1) // _BLOCK_THREADS
        records[i] = (
            blocks,
            dst,
            table,
            region.count,
            region.index,
            uid,
            mask,
            axes_at,
            len(region.axes),
        )
        for axis in region.axes:
            words[axes_at : axes_at + 3] = axis
            axes_at += 3
    return words, min(blocks, _MAX_BLOCKS)


class GpuInputFill:
    def __init__(self, driver, resources):
        self._driver = driver
        self._stack = resources
        self._module = None
        self._functions = {}
        self._tables = {}

    @classmethod
    def open(cls, resources, backend, *, stream=None):
        try:
            driver = open_driver(resources, backend=backend, stream=stream)
        except DriverUnavailable:
            return None
        return cls(driver, resources)

    def _function(self, width):
        driver = self._driver
        if width not in self._functions:
            if self._module is None:
                key = (driver.compiler.name, driver.compiler.release, driver.arch)
                image = _IMAGES.get(key)
                if image is None:
                    image = _IMAGES[key] = driver.compiler.compile(
                        DEVICE_SOURCE, driver.arch
                    )
                self._module = driver.load(image, self._stack)
            self._functions[width] = driver.function(
                self._module, f"{INPUT_FILL_PREFIX}{width}"
            )
        return self._functions[width]

    def _launch(self, width, seed, batch, clears):
        driver = self._driver
        function = self._function(width)
        words, blocks = _metadata(batch)
        with ExitStack() as scratch:
            address = driver.upload(words, scratch)
            try:
                for dst, size in clears:
                    driver.clear(dst, size)
                driver.command(
                    function,
                    (blocks, 1, 1),
                    (_BLOCK_THREADS, 1, 1),
                    (driver.pointer(address), ct.c_uint(len(batch)), ct.c_uint64(seed)),
                )()
            finally:
                driver.synchronize()
        batch.clear()
        clears.clear()

    def fill_many(self, fills, seed, *, logical=False):
        """Fill distinct input allocations with the same input seed."""
        batches = defaultdict(lambda: ([], []))
        for info, address, table in fills:
            if not info.num_elements:
                continue
            width = table.itemsize
            batch, clears = batches[width]
            if id(table) not in self._tables:
                self._tables[id(table)] = (
                    table,
                    self._driver.upload(table, self._stack),
                )
            table_address = self._tables[id(table)][1]
            end = 0
            for region, clear in fill_regions(info, logical=logical):
                if clear:
                    # A clear initializes this allocation before its first fill.
                    clears.append((address, region.count * width))
                    continue
                if not region.count:
                    continue
                # A ragged fallback can fill storage first, then overwrite it.
                # Overlapping regions must not run in the same launch.
                if len(batch) == _MAX_REGIONS or region.destination < end:
                    self._launch(width, seed, batch, clears)
                span = (
                    1 + sum((n - 1) * stride for n, stride, _ in region.axes)
                    if region.axes
                    else region.count
                )
                end = region.destination + span
                batch.append(
                    (
                        region,
                        address + region.destination * width,
                        table_address,
                        info.uid,
                        table.size - 1,
                    )
                )
        for width, (batch, clears) in batches.items():
            if batch:
                self._launch(width, seed, batch, clears)
