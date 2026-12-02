# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Engine identifiers used by hipDNN."""


def engine_name_id(name: str) -> int:
    """Hash a name with FNV-1a and return the signed 64-bit hipDNN ID."""
    value = 0xCBF29CE484222325
    for byte in name.encode():
        value = ((value ^ byte) * 0x100000001B3) % (1 << 64)
    return value - (1 << 64) if value >= 1 << 63 else value


MIOPEN_ENGINE_ID = engine_name_id("MIOPEN_ENGINE")
MIOPEN_DETERMINISTIC_ENGINE_ID = engine_name_id("MIOPEN_ENGINE_DETERMINISTIC")
