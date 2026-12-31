# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Reserve the worker reply stream before loading a runtime."""

import importlib
import os
import sys


def main() -> None:
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        importlib.import_module(sys.argv[1]).main(reply)


if __name__ == "__main__":
    main()
