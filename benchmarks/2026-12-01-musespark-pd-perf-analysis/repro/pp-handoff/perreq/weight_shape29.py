"""Measure the loader release on shape-only Muse TP8 tensors and check global config surfaces."""

from types import SimpleNamespace as S

import torch
from sglang.srt import runtime_context as rc
from sglang.srt.configs.muse_spark import MuseSparkTextConfig
from sglang.srt.runtime_context import SpawnRanks
from sglang.srt.server_args import ServerArgs
from sglang_tpu.models import muse_spark as M
from torch import nn


def count(tp=8):
    c = MuseSparkTextConfig()
    h = c.hidden_size
    hd = c.head_dim
    q = c.num_attention_heads * hd // tp
    kv = max(1, c.num_key_value_heads // tp) * hd
    e = c.num_local_experts
    p = c.moe_hidden_size
    with torch.device("meta"):

        def linear(a, b, dtype=torch.bfloat16):
            return nn.Linear(a, b, bias=False, dtype=dtype)

        dec = nn.Module()
        dec.layers = nn.ModuleList()
        for _ in range(c.num_hidden_layers):
            dec.layers.append(l := nn.Module())
            l.self_attn = a = nn.Module()
            l.mlp = m = nn.Module()
            a.qkv_proj = linear(h, q + kv * 2)
            a.gate_proj = linear(h, q)
            a.o_proj = linear(q, h)
            m.pre_expert_proj = linear(h, p // tp)
            m.post_expert_proj = linear(p, h // tp)
            m.gate = linear(h, e, torch.float32)
        dec.rotary_emb = M.MuseSparkInterleavedRope(
            hd, c.max_position_embeddings, 10000.0
        )
        n = M.free_native_weights_replaced_by_megakernel(dec)
        assert not list(dec.parameters()) and not list(dec.buffers())
        print(
            "shape only",
            c.num_hidden_layers,
            h,
            hd,
            q,
            kv,
            p,
            e,
            "released bytes",
            n,
            n / 2**30,
            "GiB",
        )

        def pages(ratio):
            return int(n // (4096 + 14336 * ratio) // 256) * 256

        print("approx full tokens", pages(1 / 16), pages(1 / 32))


def config():
    args = ServerArgs(
        model_path="dummy",
        device="cpu",
        tp_size=8,
        max_running_requests=14,
        torch_compile_max_bs=14,
        tpu_compile_bs=[1, 2, 3, 8, 14],
        disaggregation_mode="decode",
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=4,
        speculative_draft_model_path="dummy2",
        enable_torch_compile=True,
    )
    rc.publish(args, role="test", ranks=SpawnRanks(world_rank=0))
    print(
        "bounds",
        rc.get_schedule().max_running_requests,
        rc.get_exec().graph.torch_compile_max_bs,
        rc.get_exec().graph.tpu_compile_bs,
        rc.get_exec().graph.enable_torch_compile,
        rc.get_spec().speculative_num_draft_tokens,
        rc.get_spec().speculative_algorithm,
        rc.get_disagg().disaggregation_mode,
    )
    assert M._tp_decode_covers_all_steps(S(tp_size=8, moe_mode="tp", max_rows=64))
    print("verified")


count()
config()
