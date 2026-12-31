# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Transfer graph references without staging IPC tensors on the host."""

from dataclasses import asdict, dataclass

import numpy as np

from ..validation import ReferenceOutput
from .gpu_ipc import (
    IpcDescriptor,
    IpcUnavailable,
    export_tensor,
    ipc_enabled,
    open_tensor,
)


@dataclass
class SharedReference(ReferenceOutput):
    ipc: IpcDescriptor | None = None

    def host_data(self):
        if self.device_data is None:
            raise IpcUnavailable("GPU IPC reference was released")
        return super().host_data()


def _path(root, uid):
    return root / f"ref_{uid}.npy"


def save_host_references(root, outputs):
    for uid, ref in outputs.items():
        np.save(_path(root, uid), ref.host_data(), allow_pickle=False)


def stage_references(stack, root, outputs, *, host_uids=(), kept=None):
    specs = {}
    for uid, ref in outputs.items():
        spec = {"precision": ref.precision}
        if ref.device_data is not None and uid not in host_uids and ipc_enabled():
            try:
                if isinstance(ref, SharedReference):
                    ipc, tensor = ref.ipc, ref.device_data
                else:
                    ipc, tensor = stack.enter_context(export_tensor(ref.device_data))
            except IpcUnavailable:
                pass
            else:
                spec["ipc"] = asdict(ipc)
                if kept is not None:
                    kept[uid] = SharedReference(None, uid, tensor, ref.precision, ipc)
        if "ipc" not in spec:
            save_host_references(root, {uid: ref})
        specs[uid] = spec
    return specs


def open_references(stack, root, specs, *, host=False, mmap_mode=None):
    outputs = {}
    for key, spec in specs.items():
        uid = int(key)
        precision = spec["precision"]
        if not host and "ipc" in spec:
            ipc = IpcDescriptor(**spec["ipc"])
            tensor = stack.enter_context(open_tensor(ipc))
            ref = SharedReference(None, uid, tensor, precision, ipc)
            stack.callback(setattr, ref, "device_data", None)
        else:
            data = np.load(_path(root, uid), allow_pickle=False, mmap_mode=mmap_mode)
            ref = ReferenceOutput(data, uid, precision=precision)
            if isinstance(data, np.memmap):
                stack.callback(data._mmap.close)
                stack.callback(setattr, ref, "data", None)
        outputs[uid] = ref
    return outputs
