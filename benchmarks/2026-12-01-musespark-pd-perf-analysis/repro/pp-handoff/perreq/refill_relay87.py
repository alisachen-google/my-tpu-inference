"""No-device work conservation and relay test, without a model.

Execute at the root of the pinned SGLang checkout with python and the
repository root on PYTHONPATH. The ready queue starts with a fixed synthetic
population. Each sequence takes the same number of verification steps under
both policies. This is a scheduling sensitivity, not elapsed-time performance.
"""

import argparse
import json
from contextlib import ExitStack
from functools import partialmethod
from types import SimpleNamespace as S
from unittest.mock import patch

import numpy as np
import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import FakeReq
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.hooks import experimental_spec as hooks


def noop(*args, **kwargs):
    pass


def req(i, count):
    item = FakeReq(
        rid=f"test-{i}",
        i=i,
        left=count,
        kv=S(restore_done_event=None, kv_committed_len=None),
        init_next_round_input=noop,
        finished_reason=None,
        return_logprob=False,
        return_hidden_states_mode=CaptureHiddenMode.NULL,
        grammar=None,
        sampling_params=S(top_k=1),
        inflight_steps=1,
    )
    item.finished = lambda: item.left == 0
    return item


def make_batch(requests, *_):
    rows = torch.tensor([r.i for r in requests], dtype=torch.int64)
    lens = rows * 7 + 41
    b = ScheduleBatch(
        reqs=list(requests),
        enable_overlap=True,
        req_pool_indices=rows,
        req_pool_indices_cpu=rows,
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        device="cpu",
        seq_lens_cpu=lens,
        model_config=S(is_encoder_decoder=False),
        sampling_info=S(filter_batch=noop, merge_batch=noop, refresh_top_k_flags=noop),
        spec_info=HostPaddedBlockDraftInput(
            bonus_tokens=None,
            new_seq_lens=None,
            future_indices=rows,
            nxt_kv_lens_cpu=lens,
            nxt_kv_lens_sum=int(lens.sum()),
            tpu_verify_window_rows=len(requests),
        ),
    )
    b.host_pad_bs = int
    b.prepare_for_prebuilt = noop
    b.process_prebuilt = noop
    return b


def check_batch(b):
    if b.is_empty():
        return
    expected = torch.tensor([r.i for r in b.reqs])
    for mirror in [
        b.req_pool_indices_cpu,
        b.req_pool_indices,
        b.spec_info.future_indices,
    ]:
        assert torch.equal(mirror, expected)
    lens = expected * 7 + 41
    for mirror in [b.seq_lens_cpu, b.spec_info.nxt_kv_lens_cpu]:
        assert torch.equal(mirror, lens)
    assert b.spec_info.nxt_kv_lens_sum == int(lens.sum())


def hooks_for(stack):
    for name in (
        "filter_model_inputs",
        "merge_model_inputs",
        "filter_spec_input",
        "merge_spec_input",
    ):
        field = "_" + name
        original = getattr(ScheduleBatch, field)
        stack.enter_context(
            patch.object(
                ScheduleBatch,
                field,
                partialmethod(wrap_method, getattr(hooks, name), original),
            )
        )
    stack.enter_context(
        patch.object(ScheduleBatch, "init_new", staticmethod(make_batch))
    )
    stack.enter_context(patch("sglang.srt.disaggregation.decode.set_time_batch", noop))
    stack.enter_context(
        get_context().override_server_args(
            disaggregation_decode_enable_radix_cache=False,
            disaggregation_decode_host_receive_threshold=1,
        )
    )


def wrap_method(b, h, orig, *args, **kw):
    return h(orig, b, *args, **kw)


def simulate(cap, lengths, burst):
    s = Scheduler.__new__(Scheduler)
    s.grammar_manager = S(has_waiting_grammars=lambda: False)
    s.enable_overlap = True
    s.use_overlap_streams = False
    s.enable_hisparse = False
    s.kv_checksum_computer = None
    s.enable_priority_scheduling = False
    s.req_to_token_pool = S(size=cap + len(lengths))
    s.max_running_requests = cap
    s.spec_algorithm = SpeculativeAlgorithm.DFLASH
    s.tree_cache = s.model_config = s.token_to_kv_pool_allocator = s.future_map = None
    s.waiting_queue = IndexedReqList(ListKind.WAITING)
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.running_reqs = KeyedReqList(ListKind.DECODING)
    s.result_queue = []
    s.ngram_embedding_manager = S(prepare_for_forward=noop)
    s.batch_result_processor = S(process_batch_result_prebuilt=noop)

    def update(b):
        assert len(b.reqs) <= cap
        b.filter_batch()
        return b

    s.update_running_batch = update
    reqs = [req(i, int(k)) for i, k in enumerate(lengths)]
    events = np.arange(len(reqs)) // cap * burst
    sent = 0
    b = ScheduleBatch(reqs=[])
    cnt = np.zeros(len(reqs), int)
    sizes = []
    gaps = 0
    merges = 0
    while sent < len(reqs) or s.waiting_queue or s.running_reqs:
        until = int(np.searchsorted(events, len(sizes), "right"))
        if until > sent:
            move(reqs[sent:until], s.waiting_queue)
        sent = until
        old_rows = b.req_pool_indices
        old_ids = [r.i for r in b.reqs]
        before = [r for r in b.reqs if not r.finished()]
        waiting = list(s.waiting_queue)
        expected = before + waiting[: max(0, cap - len(before))]
        b = s._process_normal_decode_prebuilt_pass(b)
        if old_ids:
            assert old_rows.tolist() == old_ids
        check_batch(b)
        assert b.reqs == list(s.running_reqs)
        assert b.reqs == expected[: len(b.reqs)] and len(b.reqs) <= len(expected)
        if before and len(b.reqs) > len(before):
            merges += 1
        gaps += len(expected) - len(b.reqs)
        for r in b.reqs:
            assert not r.finished()
            r.left -= 1
            cnt[r.i] += 1
        s.running_reqs._leave([r for r in b.reqs if r.finished()])
        sizes.append(len(b.reqs))
        assert len(sizes) < int(sum(lengths)) + int(events[-1]) + len(cnt) + 1
    assert np.array_equal(cnt, lengths)
    rows = np.array(sizes)
    print(
        json.dumps(
            dict(
                cap=cap,
                burst=burst,
                steps=len(rows),
                shapes=int(np.count_nonzero(np.diff(rows))),
                rows=int(rows.sum()),
                merges=merges,
                unfilled=gaps,
                empty=int((rows == 0).sum()),
                requests=len(cnt),
            )
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=384)
    a = p.parse_args()
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    lengths = np.random.default_rng(8704).integers(1, 32, size=a.n)
    with ExitStack() as stack:
        hooks_for(stack)
        for cap in [1, 3, 4, 5, 8]:
            for burst in [0, 16, 72]:
                simulate(cap, lengths, burst)


if __name__ == "__main__":
    main()
