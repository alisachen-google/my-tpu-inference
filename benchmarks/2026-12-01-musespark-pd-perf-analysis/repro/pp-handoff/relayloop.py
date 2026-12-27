"""How long do the prefill's batches take when a stage passes results on at once? The real scheduler loop on eight stages.

Real code: SchedulerPPMixin.event_loop_pp_disagg_prefill of branch muse-main-pd-pp-relay, eight stages side by side, with its
exchange, its relay and its control sends. Stand-ins: the device (a clock per stage: a batch starts when it is launched, the
stage before has finished it and the stage's previous batch is done), the host work of a step (sleeps) and the messages
(queues; a send completes when it is received, as over gloo). Device times, host work and which steps waited for the device
while forming are those of measured batches (BATCHES, written by perreq/relaysim.py).

RELAY=next: results go on in a stage's next step, as before the change; RELAY=now: at once. Run inside the unit-test
container, from a tree of the branch:  ut.sh <tree> -s <this file>  with BATCHES, RELAY and COUNT in the environment."""
import json, os, sys, threading, time
from types import SimpleNamespace

sys.path.insert(0, "test/registered/unit/hardware_backend/tpu")
import test_pp_disagg_wave_multistage as ms  # the loops' test harness of the tree
import torch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.model_executor.forward_mode import ForwardMode

COUNT = int(os.environ.get("COUNT", 500))
BATCHES = json.load(open(os.environ["BATCHES"]))[:COUNT]
SIZE, DEPTH = 8, 2


class Device:
    """When batch n is done on stage k; launches may come in any order."""

    def __init__(self):
        self.cv, self.at, self.end = threading.Condition(), {}, {}

    def launch(self, k, n):
        with self.cv:
            self.at[k, n] = time.monotonic()
            todo = [(k, n)]
            while todo:
                k, n = todo.pop()
                if (k, n) in self.end or (k, n) not in self.at:
                    continue
                before = [(k - 1, n)] * (k > 0) + [(k, n - 1)] * (n > 0)
                if any(x not in self.end for x in before):
                    continue
                start = max([self.at[k, n]] + [self.end[x] for x in before])
                self.end[k, n] = start + BATCHES[n]["device"][k] / 1000
                todo += [(k + 1, n), (k, n + 1)]
            self.cv.notify_all()

    def wait(self, k, n, stop):
        if n < 0:
            return
        with self.cv:
            while (k, n) not in self.end:
                self.cv.wait(0.05)
                if stop.is_set():
                    raise ms.Stopped
            end = self.end[k, n]
        time.sleep(max(0, end - time.monotonic()))


class Handoff(ms.BufferedHandoff):
    def __init__(self, rank, device, stop):
        super().__init__(rank)
        self.device, self.stop, self.n = device, stop, -1

    def end_iteration(self, tensors):
        if tensors is not None:
            self.n += 1
            self.device.wait(self.rank, self.n - DEPTH, self.stop)  # room for one more transfer


def run(relay):
    fabric, device = ms.Fabric(SIZE), Device()
    formed = {}
    stages = []
    for rank in range(SIZE):
        scheduler, handoff = ms.stage(fabric, rank, DisaggregationMode.PREFILL, [ForwardMode.EXTEND] * COUNT, handoff=Handoff(rank, device, fabric.stop))
        stages.append(scheduler)

        def form(running_batch, rank=rank, plan=scheduler.get_new_batch_prefill):
            n = fabric.steps[rank]
            if n < COUNT:
                time.sleep(BATCHES[n]["before"] / 1000)
                if BATCHES[n]["fence"]:
                    device.wait(rank, n - 1, fabric.stop)
                time.sleep(BATCHES[n]["after"] / 1000)
                formed[rank, n] = time.monotonic()
            return plan(running_batch)

        def launch(current, proxy, rank=rank, run_batch=scheduler.run_batch):
            time.sleep(BATCHES[current.ordinal]["launch"] / 1000)
            device.launch(rank, current.ordinal)
            return run_batch(current, proxy)

        scheduler.get_new_batch_prefill, scheduler.run_batch = form, launch
        if rank == SIZE - 1:

            def send(data, send=scheduler._pp_send_dict_to_next_stage, **kwargs):
                device.wait(SIZE - 1, int(data["next_token_ids"][0]), fabric.stop)  # copied off the device
                time.sleep(0.004)
                return send(data, **kwargs)

            scheduler._pp_send_dict_to_next_stage = send
        if relay == "next":
            scheduler._pp_pd_relay_outputs = lambda outputs: outputs
            scheduler._pp_pd_keep_output_send = lambda: None
    wait = fabric.stop.wait
    fabric.stop.wait = lambda timeout=None: wait(COUNT if timeout == 15 else timeout)  # the harness allows 15 s
    ms.run_loops(fabric, stages)
    assert not fabric.errors, fabric.errors
    lo, hi = 20, COUNT - 20
    mean = lambda x: sum(x) / len(x)
    steps = range(lo, hi)
    late = [1000 * mean([max(0, device.at[k, n] - max(device.end[k, n - 1], device.end[k - 1, n])) for n in steps]) for k in range(1, SIZE)]
    interval = 1000 * (device.at[0, hi] - device.at[0, lo]) / (hi - lo)
    trip = 1000 * mean([device.end[SIZE - 1, n] - device.at[0, n] for n in steps])
    print(f"\nrelay {relay:4s}: interval {interval:.0f} ms, trip {trip:.0f} ms, launch late on stages 1-7: " + " ".join(f"{x:.0f}" for x in late) + f", sum {sum(late):.0f} ms ({hi - lo} batches)", flush=True)
    return interval


def test_relay():
    assert hasattr(SchedulerPPMixin, "_pp_pd_relay_outputs"), "needs branch muse-main-pd-pp-relay"
    found = {relay: run(relay) for relay in os.environ.get("RELAY", "next,now").split(",")}
    if len(found) == 2:
        print(f"launches a second: {found['next'] / found['now'] - 1:+.1%}")
