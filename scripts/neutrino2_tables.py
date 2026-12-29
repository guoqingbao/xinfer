"""Emit only format constants missing from FERMV510. No access to the model."""
import sys

# python -c would otherwise resolve imports from the current working directory.
if sys.path[0] == "":
    sys.path.pop(0)

import torch
from fermion._neutrino2._gpu import _codec as codec

torch.set_num_threads(1)


def write(tensor):
    sys.stdout.buffer.write(tensor.astype("<f4").tobytes())


def rotation(layer, name, width):
    block, seed = codec.rot_spec_for(layer, name, width)
    write(codec.r3_signs(layer, seed, width, "cpu").float().numpy())
    write(codec.rot_ortho_q(layer, seed, width // block, "cpu").float().numpy())


for bits in (3, 4, 5):
    write(codec.NF_CENTROIDS_NP[bits])
for name in ("embed", "head"):
    rotation(0, name, 2304)
for layer in range(24):
    rotation(layer, "self_attn.q_proj.linear", 2304)
    rotation(layer, "self_attn.o_proj.linear", 3072)
    rotation(layer, "gu", 2304)
    rotation(layer, "dn", 1152)
