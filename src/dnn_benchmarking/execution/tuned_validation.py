# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Stage references for validation inside a tuned child."""

import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass

from ..config.benchmark_config import SuiteConfig, ValidationConfig
from ..metrics._diagnostic import warn_once
from .correctness import check_correctness
from .gpu_ipc import IpcUnavailable
from .reference_transfer import open_references, save_host_references, stage_references


_VALIDATION_FILE = "validation.json"
IPC_FAILURE = "reference_ipc"


class ReferenceIpcUnavailable(RuntimeError):
    pass


@dataclass
class TunedValidation:
    config: SuiteConfig
    references: dict

    @property
    def has_device_references(self):
        return any(ref.device_data is not None for ref in self.references.values())

    def check(self, buffers, infos):
        return check_correctness(
            buffers,
            infos,
            self.references,
            self.config.validation.provider.value,
            self.config,
        )


def _close_reference_views(views, on_close_error):
    try:
        views.close()
    except Exception as exc:
        warn_once("oracle", f"tuned child could not close GPU reference views: {exc}")
        if on_close_error is not None:
            on_close_error(exc)


def load_validation(stack, root, on_close_error=None):
    manifest = root / _VALIDATION_FILE
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text())
    config = SuiteConfig(validation=ValidationConfig(**data["validation"]))
    views = ExitStack()
    stack.callback(_close_reference_views, views, on_close_error)
    try:
        refs = open_references(views, root, data["outputs"], mmap_mode="r")
    except IpcUnavailable as exc:
        raise ReferenceIpcUnavailable(str(exc)) from exc
    return TunedValidation(config, refs)


def run_with_references(run, root, validation, references, host_uids, failure_file):
    if references is None:
        return run()
    manifest = root / _VALIDATION_FILE
    settings = asdict(validation)
    with ExitStack() as exports:
        specs = stage_references(exports, root, references, host_uids=host_uids)
        manifest.write_text(json.dumps({"outputs": specs, "validation": settings}))
        try:
            return run()
        except ReferenceIpcUnavailable:
            fallback = {
                uid: references[uid] for uid, spec in specs.items() if "ipc" in spec
            }
            if not fallback:
                raise
    save_host_references(root, fallback)
    for uid in fallback:
        del specs[uid]["ipc"]
    manifest.write_text(json.dumps({"outputs": specs, "validation": settings}))
    (root / failure_file).unlink()
    return run()
