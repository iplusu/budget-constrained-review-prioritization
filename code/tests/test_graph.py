"""Graph tensor spec, representation controls, zero-edge readout (L196, L341, Appendix B L478, L498)."""
import numpy as np
import pytest

from ecr import config as C
from ecr import features as F
from ecr import graph as G
from ecr import retention as RT


def test_representation_checks(registry):
    frame = F.context_frame(registry)
    res = G.representation_checks(frame, F.Codes.from_frame(frame))
    assert all(res.values()), res


def test_graph_arrays_c0_and_pathways(registry):
    frame = F.context_frame(registry)
    codes = F.Codes.from_frame(frame)
    x = np.zeros((len(frame), 5), np.float32)
    c0 = RT.retained_masks(frame, "S0", "C0")
    full = RT.retained_masks(frame, "S0", "CFULL")
    a0 = G.build_graph_arrays(frame, codes, x, c0)
    assert all(e.shape[1] == 0 for e in a0["edges"].values())
    assert not a0["x"]["user"].any() and not a0["x"]["business"].any()  # neutral entity inputs
    ao = G.build_graph_arrays(frame, codes, x, full, pathway="author_only")
    assert ao["edges"][("business", "has", "review")].shape[1] == 0
    assert ao["edges"][("user", "writes", "review")].shape[1] == len(frame)
    sh = G.build_graph_arrays(frame, codes, x, full, representation="SH-Full",
                              full_A_proc=np.ones((len(frame), 14), np.float32))
    assert sh["x"]["user"].any()
    assert set(map(tuple, C_EDGE)) == set(ao["edges"])


C_EDGE = G.GRAPH_SPEC["edge_types"]


def test_zero_edge_forward_finite(registry):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from ecr.models import graphsage
    frame = F.context_frame(registry)
    codes = F.Codes.from_frame(frame)
    x = np.random.default_rng(0).normal(size=(len(frame), 6)).astype(np.float32)
    for kind in ("sage", "hgt"):
        for lvl in ("C0", "CFULL"):
            arr = G.build_graph_arrays(frame, codes, x, RT.retained_masks(frame, "S0", lvl))
            net = graphsage.make_graph_net(kind, {t: arr["x"][t].shape[1] for t in graphsage.NODE_TYPES}, 16, 0.0,
                                           graphsage.metadata_of(arr))
            xs = {t: torch.from_numpy(v) for t, v in arr["x"].items()}
            es = {tuple(r): torch.from_numpy(e) for r, e in arr["edges"].items()}
            out = net(xs, es)
            assert torch.isfinite(out).all() and out.shape[0] == len(frame)
