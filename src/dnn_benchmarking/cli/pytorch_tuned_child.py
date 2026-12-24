# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Entry point of the tuned-PyTorch child process.

``python -m dnn_benchmarking.cli.pytorch_tuned_child <dnn-benchmark args>``
turns on PyTorch's exhaustive conv search, then runs the normal CLI. The
parent (``execution.oracle``) sets the tuned PyTorch selection state before
this process imports torch and supplies the arguments for one timed row.
"""

import sys

from ..execution.tuned_cleanup import release_tuned_memory, serve_cli


def _run(argv=None, *, persistent=False):
    import torch

    from .main import main

    torch.backends.cudnn.benchmark = True
    return main(argv, tuned_child=True, tuned_worker=persistent)


def _request(argv):
    code = _run(argv, persistent=True)
    retire = not code and release_tuned_memory()
    return {"returncode": code, "retire": retire}


def serve_stdin(reply):
    serve_cli(_request, reply)


if __name__ == "__main__":
    sys.exit(_run())
