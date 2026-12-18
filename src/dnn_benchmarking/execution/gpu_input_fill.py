import ctypes as ct
from contextlib import ExitStack

import numpy as np

from .input_layout import fill_regions
from .philox import DEVICE_SOURCE, INPUT_FILL_PREFIX
from .synthetic_driver import DriverUnavailable, open_driver


_IMAGES: dict[tuple[str, str, str], bytes] = {}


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

    def synchronize(self):
        self._driver.synchronize()

    def fill(self, info, address, seed, table, *, logical=False):
        driver = self._driver
        width = table.itemsize
        if not info.num_elements:
            return
        if width not in self._functions:
            if self._module is None:
                key = (driver.compiler.name, driver.compiler.release, driver.arch)
                image = _IMAGES.get(key)
                if image is None:
                    image = _IMAGES[key] = driver.compiler.compile(
                        DEVICE_SOURCE, driver.arch
                    )
                self._module = driver.load(image, self._stack)
                self._stack.callback(driver.synchronize)
            self._functions[width] = driver.function(
                self._module, f"{INPUT_FILL_PREFIX}{width}"
            )
        if id(table) not in self._tables:
            self._tables[id(table)] = (table, driver.upload(table, self._stack))
        table_address = self._tables[id(table)][1]
        word = ct.c_uint64
        for region, clear in fill_regions(info, logical=logical):
            if clear:
                driver.clear(address, region.count * width)
                continue
            if not region.count:
                continue
            with ExitStack() as scratch:
                axes = (
                    driver.upload(np.asarray(region.axes, dtype=np.uint64), scratch)
                    if region.axes
                    else 0
                )
                driver.command(
                    self._functions[width],
                    (min((region.count + 255) // 256, 65535), 1, 1),
                    (256, 1, 1),
                    (
                        driver.pointer(address + region.destination * width),
                        driver.pointer(table_address),
                        driver.pointer(axes),
                        ct.c_uint(len(region.axes)),
                        word(region.count),
                        word(region.index),
                        word(seed),
                        word(info.uid),
                        ct.c_uint(table.size - 1),
                    ),
                )()
                if axes:
                    driver.synchronize()
