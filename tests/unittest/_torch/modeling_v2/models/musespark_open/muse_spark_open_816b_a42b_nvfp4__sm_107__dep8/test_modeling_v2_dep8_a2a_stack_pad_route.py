# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen lever ``a2a_stack_pad_route``: ``gen_pad_route``'s real-row word on the a2a_stack dispatch.

CPU (no device, no library build):
* both dispatch kernels (``lxm_dispatch_kernel``, ``lxm_dispatch_tok_kernel``) read the routed rows after their grid
  dependency, gate every id load, payload load, histogram and within-source count on the routed prefix, and keep
  ``c < L`` only for the combine words (so a padding row's are written -1);
* the ctypes ``DispatchArgs`` mirrors ``astk::LXMArgs`` field by field (``real_rows`` last), the library's ABI is 2 on
  both sides;
* the dispatch's reference: a source's rows at and past its real rows are exactly rows past ``L`` (rows, ids,
  metadata of every target as with those rows absent; their combine words -1);
* the installer refuses without the word or the stack protocol, hands every stack protocol the word, is idempotent;
  the protocol passes it to the dispatch; the lever sits right after ``a2a_dispatch_lean``.
GPU (one rank, every grid): ``ops/comm/test_modeling_v2_a2a_stack_entries.py`` (``PAD_CASES``).
"""

from __future__ import annotations

import ast
import pathlib
import re
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)

PKG = "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"


def _source(rel: str) -> str:
    """A source file of this commit by path: the repo tree this test file sits in (the CPU suite's payload exports the
    commit's tensorrt_llm/ next to its tests; the installed package may be the image's)."""
    here = pathlib.Path(__file__).resolve()
    for root in here.parents:
        if (root / PKG).is_dir() and (root / "tests").is_dir():
            return (root / PKG / rel).read_text()
    raise FileNotFoundError(f"no repo tree with {PKG} above {here}")


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _kernel_bodies():
    src = _strip_comments(_source("ops/comm/_a2a/as_kernels.cuh"))
    a = src.index("lxm_dispatch_kernel(const LXMArgs a)")
    b = src.index("lxm_dispatch_tok_kernel(const LXMArgs a)")
    c = src.index("__global__", b)
    return {"lxm_dispatch_kernel": src[a:b], "lxm_dispatch_tok_kernel": src[b:c]}


@pytest.mark.parametrize("name", ["lxm_dispatch_kernel", "lxm_dispatch_tok_kernel"])
def test_the_kernel_routes_only_the_prefix_and_writes_every_rows_combine_words(name):
    body = _kernel_bodies()[name]
    # L itself: only the combine-words row test
    assert re.findall(r"\ba\.L\b", body) == ["a.L"], "a.L is used for more than has_tok"
    assert "bool const has_tok = c < a.L;" in body
    uses = [m.start() for m in re.finditer(r"\bhas_tok\b", body)]
    assert len(uses) == 2, "has_tok guards more than the combine words"
    guard = body[uses[1] - 40:uses[1] + 10]
    assert re.search(r"if \(tid < 32 &&( j == 0 &&)? has_tok\)", guard), guard
    # the routed prefix is read after the grid dependency, before any id / payload load
    wait = body.index("cudaGridDependencySynchronize();")
    read = body.index("int const Lr = lxm_routed_rows(a);")
    assert wait < read < body.index("bool const routes = c < Lr;") < body.index("a.experts")
    assert "(routes && lane < 8) ? a.experts[c * 8 + lane] : -1" in body
    assert "if (routes && tid >= 2 && tid < 147)" in body
    # every other row bound is the prefix
    assert "if (META && tid < Lr)" in body
    assert "bool const tv = tid < Lr;" in body and "bool const tv2 = t < Lr;" in body
    assert "for (int base = blockDim.x; base < Lr; base += blockDim.x)" in body
    assert body.count("&& routes &&") == 2 and "&& has_tok &&" not in body
    if name == "lxm_dispatch_tok_kernel":
        assert "if (LEAN && META && (int) blockDim.x + tid < Lr)" in body


def test_the_routed_rows_helper_is_v2s_clamp():
    src = _strip_comments(_source("ops/comm/_a2a/as_kernels.cuh"))
    helper = src[src.index("DEP8_DI int lxm_routed_rows(LXMArgs const& a)"):]
    helper = helper[:helper.index("}") + 1]
    assert "if (a.real_rows == nullptr)" in helper and "return a.L;" in helper
    assert "int const r = *a.real_rows;" in helper
    assert "return r < 0 ? 0 : (r < a.L ? r : a.L);" in helper


def _c_struct_fields(src: str, name: str):
    body = src[src.index(f"struct {name}\n{{") + len(f"struct {name}\n{{"):]
    body = _strip_comments(body[:body.index("};")])
    names = []
    for decl in body.split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        first, *rest = decl.split(",")
        names.append(first.replace("*", " ").split()[-1])
        names.extend(r.strip() for r in rest)
    return names


def _ctypes_stack_fields():
    tree = ast.parse(_source("ops/comm/_a2a/library.py"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_bind_a2a_stack")
    cls = next(n for n in fn.body if isinstance(n, ast.ClassDef) and n.name == "DispatchArgs")
    assign = next(n for n in cls.body if isinstance(n, ast.Assign) and n.targets[0].id == "_fields_")
    return [(elt.elts[0].value, ast.unparse(elt.elts[1])) for elt in assign.value.elts]


def test_the_ctypes_struct_mirrors_lxmargs_and_the_abi_is_2():
    c_names = _c_struct_fields(_strip_comments(_source("ops/comm/_a2a/as_kernels.cuh")), "LXMArgs")
    py = _ctypes_stack_fields()
    assert [n for n, _ in py] == c_names
    assert c_names[-1] == "real_rows" and py[-1] == ("real_rows", "c_vp")
    cu = _strip_comments(_source("ops/comm/_a2a/dep8_a2a_stack.cu"))
    abi = cu[cu.index("EXPORT int dep8_a2a_stack_abi()"):]
    assert re.search(r"return 2;", abi[:abi.index("}")])
    lib_src = _source("ops/comm/_a2a/library.py")
    assert '("dep8_a2a_stack.cu", "as_kernels.cuh", "hop_kernels.cuh", "a2a_v2.cuh"), 2, _bind_a2a_stack' in lib_src


# ----------------------------------------------------------------------------------------------- the reference


def _inputs(L, experts, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 256, (L, 2048), generator=g, dtype=torch.uint8)
    sf = torch.randint(0, 256, (L, 256), generator=g, dtype=torch.uint8)
    ids = torch.rand(L, experts, generator=g).topk(8, dim=1).indices.to(torch.int32).contiguous()
    sc = torch.rand(L, 8, generator=g).to(torch.bfloat16)
    return ids, [x, sf, ids, sc]


@pytest.mark.parametrize("real", [[5, 12, 0, 3], [12, 12, 12, 12], [0, 0, 0, 0], [1 << 30, 7, 11, 2]])
def test_the_reference_treats_rows_past_the_word_as_rows_past_l(real):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm.a2a_stack_dispatch import (  # noqa: E501
        a2a_stack_dispatch,
    )

    ep, experts, L, rmax, tile = 4, 32, 12, 16, 8
    srcs = [_inputs(L, experts, 31 + s) for s in range(ep)]
    padded = a2a_stack_dispatch.reference([s[0] for s in srcs], [s[1] for s in srcs], ep, experts, rmax, tile,
                                          per_rank_real_rows=real)
    keep = [max(0, min(L, r)) for r in real]
    trunc = a2a_stack_dispatch.reference([s[0][:k] for s, k in zip(srcs, keep)],
                                         [[p[:k] for p in s[1]] for s, k in zip(srcs, keep)], ep, experts, rmax, tile)
    for r in range(ep):
        assert torch.equal(padded["routed"][r], trunc["routed"][r])
        assert torch.equal(padded["ids"][r], trunc["ids"][r])
        for a, b in zip(padded["rows"][r], trunc["rows"][r]):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for key in ("e2p", "cta_batch", "cta_mnlim"):
            assert torch.equal(padded["meta"][r][key], trunc["meta"][r][key]), key
        for key in ("p2t", "num_nonexit", "perm_size"):
            assert padded["meta"][r][key] == trunc["meta"][r][key], key
    for s, k in enumerate(keep):
        for key in ("topk_target", "topk_send"):
            assert torch.equal(padded[key][s][:k], trunc[key][s]), key
            assert bool((padded[key][s][k:] == -1).all()), f"source {s}: a padding row's {key} is not -1"
    full = a2a_stack_dispatch.reference([s[0] for s in srcs], [s[1] for s in srcs], ep, experts, rmax, tile)
    if all(k == L for k in keep):
        assert all(torch.equal(full["ids"][r], padded["ids"][r]) for r in range(ep))


# ----------------------------------------------------------------------------------------------- the lever


def _stacks(n):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.a2a_stack import (  # noqa: E501
        StackProtocol,
    )

    out = []
    for _ in range(n):
        p = StackProtocol.__new__(StackProtocol)  # the installer reads and sets real_rows only
        p.real_rows = None
        out.append(p)
    return out


def _shell(protocols):
    layers = [SimpleNamespace(feed_forward=SimpleNamespace(experts=SimpleNamespace(
        comm=SimpleNamespace(_d8_protocols=tuple(protocols[i:i + 1]))))) for i in range(len(protocols))]
    return SimpleNamespace(llm=SimpleNamespace(model=SimpleNamespace(layers=layers)))


@pytest.fixture
def local_install(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
        dispatch as dispatch_module,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        a2a_decode,
    )

    monkeypatch.setattr(dispatch_module, "agreed_install", lambda mapping, fn: fn())
    monkeypatch.setattr(gen_levers, "_weights_mapping", lambda shell: None)
    saved = a2a_decode.real_rows_word()
    yield a2a_decode
    a2a_decode.set_real_rows(saved)


def test_the_installer_needs_the_word_and_the_stack(local_install):
    local_install.set_real_rows(None)
    with pytest.raises(ValueError, match="gen_pad_route"):
        gen_levers.install_a2a_stack_pad_route(_shell(_stacks(2)))
    local_install.set_real_rows(torch.zeros(1, dtype=torch.int32))
    with pytest.raises(ValueError, match="sm103_expert_stack"):
        gen_levers.install_a2a_stack_pad_route(_shell([]))


def test_the_installer_hands_every_stack_the_word_once(local_install):
    word = torch.full((1,), 1 << 30, dtype=torch.int32)
    local_install.set_real_rows(word)
    stacks = _stacks(3)
    assert gen_levers.install_a2a_stack_pad_route(_shell(stacks)) is True
    assert all(p.real_rows is word for p in stacks)
    assert gen_levers.install_a2a_stack_pad_route(_shell(stacks)) is False


def test_the_protocol_passes_the_word_to_the_dispatch(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        a2a_stack,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm import (  # noqa: E501
        a2a_stack_dispatch as dispatch_op,
    )

    seen = {}

    class Stop(Exception):
        pass

    def fake_dispatch(*args, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(dispatch_op, "a2a_stack_dispatch", fake_dispatch)
    monkeypatch.setattr(a2a_stack, "_topk_offsets", lambda comm: (0, 0))
    monkeypatch.setattr(a2a_stack, "_TOKEN_GRID_SEEN", [True])
    monkeypatch.setattr(a2a_stack, "_LEAN_SEEN", [True])
    for word in (None, torch.zeros(1, dtype=torch.int32)):
        p = a2a_stack.StackProtocol.__new__(a2a_stack.StackProtocol)
        p.real_rows, p.token_grid, p.lean, p.stamps, p.pdl, p.timeout_cycles = word, True, True, None, True, 1
        p.tactic = lambda rows: (8, 0)
        meta = {k: None for k in ("e2p", "p2t", "cta_batch", "cta_mnlim", "num_nonexit", "perm_size")}
        p.state = SimpleNamespace(next_parity=lambda: 0, buffers=meta, lx=None, hy=None)
        comm = SimpleNamespace(ep_size=16, ep_rank=0, num_experts=256, workspace=None)
        with pytest.raises(Stop):
            p.dispatch(comm, torch.zeros((4, 8), dtype=torch.int32), [None] * 4, 32, 2)
        assert seen["real_rows"] is word


def test_the_lever_is_named_after_a2a_dispatch_lean_and_defaults_off():
    assert gen_levers.LEVERS.index("a2a_stack_pad_route") == gen_levers.LEVERS.index("a2a_dispatch_lean") + 1
    assert "a2a_stack_pad_route" not in gen_levers.requested({})
