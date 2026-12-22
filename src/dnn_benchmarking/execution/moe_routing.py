import numpy as np

from ..graph.loader import tensors_by_uid
from ..graph.varlen import node_value


def routing_mode(value):
    if value is None:
        return "NONE"
    if type(value) is int and 0 <= value < 3:
        return ("NONE", "GATHER", "SCATTER")[value]
    return str(value).upper()


def offset_groups(count, experts):
    if experts > 0 and count >= experts:
        if count > experts and (count - 1) % experts == 0:
            return count - 1
        if count % experts == 0:
            return count
    raise ValueError("Grouped matmul needs one offset per group and an optional end")


def generate_moe_routing(graph, infos):
    specs = tensors_by_uid(graph or {})
    inputs = {
        info.uid: info
        for info in infos
        if not (info.is_output or info.is_virtual or info.is_pass_by_value)
    }
    controls = {}
    for node in (graph or {}).get("nodes", []):
        kind = node.get("type")
        if kind not in ("MoeGroupedMatmulAttributes", "MoeGroupedMatmulBwdAttributes"):
            continue

        def value(name, section="inputs"):
            return node_value(node, name, (section, "attributes", "parameters"))

        def dims(role, section="inputs"):
            return specs.get(value(f"{role}_tensor_uid", section), {}).get("dims") or ()

        backward = kind == "MoeGroupedMatmulBwdAttributes"
        mode = "NONE" if backward else routing_mode(value("mode"))
        token = dims("token")
        index = dims("token_index")
        weight = dims("dweight", "outputs") if backward else dims("weight")
        offset = inputs.get(value("first_token_offset_tensor_uid"))
        routed = index if mode == "GATHER" else token
        if (
            offset is not None
            and offset.uid not in controls
            and len(routed) == len(weight) == 3
            and offset.dims[1:] == [1, 1]
        ):
            count = offset.dims[0]
            try:
                groups = offset_groups(count, weight[0])
            except ValueError:
                continue
            values = np.arange(count, dtype=np.int64) * routed[1] // groups
            controls[offset.uid] = values.astype(offset.dtype.numpy).reshape(
                offset.dims
            )

        if len(token) != 3 or token[1] <= 0 or mode not in ("GATHER", "SCATTER"):
            continue
        top_k = 1 if mode == "GATHER" else value("top_k")
        if type(top_k) is not int or top_k <= 0:
            continue
        for role in ("token_index", "token_ks"):
            info = inputs.get(value(f"{role}_tensor_uid"))
            if info is None or info.uid in controls:
                continue
            rows = np.arange(info.num_elements - 1, -1, -1, dtype=np.int64)
            if role == "token_ks":
                values = rows % top_k
            else:
                values = (rows // top_k) % token[1]
            controls[info.uid] = values.astype(info.dtype.numpy).reshape(info.dims)
    return controls
