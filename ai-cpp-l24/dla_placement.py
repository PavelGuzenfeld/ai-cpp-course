#!/usr/bin/env python3
"""Counts LayerType entries in trtexec's --exportLayerInfo JSON: DLA vs every other type except Reformat and NoOp.
A DLA entry is a fused subgraph, not one ResNet50 layer. The optional build log adds its fallback-warning count."""

import json
import re
import sys

NOT_PLACEMENT = {"Reformat", "NoOp"}
FALLBACK = re.compile(r"Switching this layer's device type to GPU")


def count_placement(layer_info):
    kinds = [layer["LayerType"] for layer in layer_info["Layers"]]
    dla = kinds.count("DLA")
    gpu = sum(kind not in NOT_PLACEMENT and kind != "DLA" for kind in kinds)
    return dla, gpu


def count_fallbacks(path):
    with open(path) as handle:
        return sum(bool(FALLBACK.search(line)) for line in handle)


def main(argv):
    if len(argv) not in (1, 2):
        print("usage: dla_placement.py LAYER_INFO_JSON [BUILD_LOG]", file=sys.stderr)
        return 2
    try:
        with open(argv[0]) as handle:
            dla, gpu = count_placement(json.load(handle))
        fallbacks = count_fallbacks(argv[1]) if len(argv) == 2 else None
    except OSError as error:
        print(f"dla_placement: {error}", file=sys.stderr)
        return 1
    except (ValueError, KeyError, TypeError) as error:
        print(f"dla_placement: {argv[0]}: {error!r}", file=sys.stderr)
        return 1
    if dla + gpu == 0:
        print(f"dla_placement: no placement entries in {argv[0]}", file=sys.stderr)
        return 1
    line = f"ResNet50 DLA engine placement: DLA {dla} fused subgraphs, GPU {gpu} layers (Reformat and NoOp not counted)"
    if fallbacks is not None:
        line += f"; build log: {fallbacks} layers switched to GPU"
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
