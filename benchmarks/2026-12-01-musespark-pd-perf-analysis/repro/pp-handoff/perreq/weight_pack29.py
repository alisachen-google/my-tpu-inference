"""Test the TPU loader on CPU with compact initialized weights; no TPU compilation."""

from contextlib import ExitStack
from types import SimpleNamespace as S
from unittest.mock import patch

import torch
from sglang.srt import runtime_context as R
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang_tpu import envs
from sglang_tpu.megakernels.muse_megakernel import ops as O
from sglang_tpu.models import muse_spark as M
from torch import nn


def norm(n):
    result = M.MuseSparkRMSNorm(n, 1e-6)
    result.weight.data.normal_()
    return result


def net():
    torch.manual_seed(56791)
    H = 1024
    E = 8
    P = 128
    q = 2
    kv = 1
    hd = 128
    L = 2

    def linear(a, b, dtype=torch.bfloat16):
        return nn.Linear(a, b, bias=False, dtype=dtype)

    def gate():
        return S(alpha=torch.rand(H), beta=torch.rand(H))

    model = nn.Module()
    model.text_config = S(
        hidden_size=H,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-6,
        layer_types=["full_attention", "sliding_attention"],
        layer_rope_theta=[0.0, 10000.0],
        sliding_window=2048,
    )
    model.model = dec = nn.Module()
    dec.norm = norm(H)
    dec.rotary_emb = M.MuseSparkInterleavedRope(hd, 1024, 10000.0)
    dec.layers = nn.ModuleList()
    dec.embed_tokens = nn.Embedding(88, H, dtype=torch.bfloat16)
    for _ in range(L):
        dec.layers.append(layer := nn.Module())
        layer.self_attn = t = nn.Module()
        t.head_dim = hd
        t.num_heads = q
        t.num_kv_heads = kv
        t.query_scale = 1.0
        t.qkv_proj = linear(H, (q + 2 * kv) * hd)
        t.o_proj = linear(q * hd, H)
        t.gate_proj = linear(H, q * hd)
        layer.mlp = m = nn.Module()
        m.num_experts = E
        m.top_k = 2
        m.expert_hidden_size = P
        m.router_multiplier = 1.0
        m.route_scale = 1.0
        m.route_eps = 1e-6
        m.pre_expert_proj = linear(H, P)
        m.post_expert_proj = linear(P, H)
        m.gate = linear(H, E, torch.float32)
        m.pre_expert_norm = norm(P)
        m.post_expert_norm = norm(P)
        m.register_buffer("e_score_correction_bias", torch.randn(E))
        m.experts = x = nn.Module()
        for name, shape in [("w13", (E, P, 2 * P)), ("w2", (E, P, P))]:
            x.register_buffer(
                name + "_weight", torch.randn(shape).to(torch.float8_e4m3fn)
            )
            x.register_buffer(name + "_weight_scale", torch.rand(E, 2, P))
        layer.post_attention_layernorm = S(weight=None)
        layer.input_layernorm = norm(H)
        layer.pre_feedforward_layernorm = norm(H)
        layer.post_feedforward_layernorm = norm(H)
        layer.post_attention_residual_gate = gate()
        layer.post_feedforward_residual_gate = gate()
    model.lm_head = linear(H, 88)
    model._megakernel_enabled = True
    model._pp_stage_enabled = False
    return model


def pack(flag):
    model = net()
    par = S(
        moe_ep_size=1,
        moe_tp_size=8,
        tp_size=8,
        attn_tp_size=8,
        attn_dcp_size=1,
        tp_rank=0,
    )

    def size():
        return sum(
            v.nbytes for v in [*model.model.parameters(), *model.model.buffers()]
        )

    before = size()
    with ExitStack() as stack:
        for mod, k, v in [
            (R, "get_parallel", par),
            (M, "get_parallel", par),
            (M, "get_disagg", S(disaggregation_mode="decode" if flag else "null")),
            (M, "get_schedule", S(max_running_requests=14)),
            (
                M,
                "get_spec",
                S(speculative_algorithm="DFLASH", speculative_num_draft_tokens=4),
            ),
            (
                M,
                "get_exec",
                S(
                    graph=S(
                        enable_torch_compile=True,
                        torch_compile_max_bs=14,
                        tpu_compile_bs=(1, 2, 4, 8, 14),
                    )
                ),
            ),
        ]:
            stack.enter_context(patch.object(mod, k, return_value=v))
        stack.enter_context(patch.object(O, "_register_op"))
        stack.enter_context(patch.object(torch.accelerator, "synchronize"))
        stack.enter_context(patch("sglang_tpu.fp8_lm_head.TpuFp8LmHeadMethod"))
        stack.enter_context(envs.envs.SGLANG_TPU_MUSE_MK_MAX_ROWS.override(64))
        assert model._pp_stage_enabled is False
        with torch.no_grad():
            M.MuseSparkForConditionalGeneration.precompile_kernels_after_loading(model)
    mk = model._megakernel
    print("dedicated decode", flag, "released", before - size(), flush=True)
    for b in range(1, 15):
        assert mk.handles(S(forward_mode=ForwardMode.DECODE), b)
        assert mk.handles(S(forward_mode=ForwardMode.TARGET_VERIFY), b * 4)
    assert not mk.handles(S(forward_mode=ForwardMode.TARGET_VERIFY), 68)
    assert not mk.handles(S(forward_mode=ForwardMode.EXTEND), 1024)
    return model


a = pack(False)
b = pack(True)


def data(module):
    return {
        name: val.detach().contiguous().view(torch.uint8)
        for name, val in [*module.named_buffers(), *module.named_parameters()]
    }


x, y = data(a._megakernel), data(b._megakernel)
assert x.keys() == y.keys()
for k in x:
    assert x[k].numel() > 0 and torch.equal(x[k], y[k]), k
print(len(x), "packed buffers, bytes", sum(v.numel() for v in x.values()))
x, y = data(a.model), data(b.model)
for k in y:
    assert torch.equal(x[k], y[k]), k
print(
    "kept", len(y), "removed", len(x.keys() - y.keys()), "surviving tensors unchanged"
)
