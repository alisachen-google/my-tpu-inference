"""PP release sensitivity under a rescaled recorded workload.

For each tested replay, keep the measured batches and all eight stage edges.
A gap includes all unexplained delay from the modeled predecessors to a run,
not just avoidable scheduling time. This is not an online queue model.
"""

import numpy as np
from pp_credit_exposure import events


def inputs(stages, mass, rows, clients, n):
    v = np.load(stages / (n + ".stages.npz"))["v"]
    r = np.load(rows / (n + ".rows.npz"))
    d = np.load(stages / "strict" / (n + ".ext.npz"))
    valid = np.load(mass / (n + ".edge.mass.npz"))["valid"]
    y = np.load(clients / (n + ".clients.npy"))
    t = y[:, 1].min()
    day = int(t // 86400) * 86400
    known, boot, *_ = events(v, d["x"], d["ages"], r, valid, day)
    chosen = y[:, 11] == 1
    index = y[chosen, 13].astype(int)
    np.testing.assert_allclose(v[index, 7, 2] + day, y[chosen, 10], rtol=0, atol=1.0e-6)
    assert len(index) == sum(valid)
    # Keep the earlier roots and unresolved batches at their observed ingress
    # constraints. Only the 8-rank graph is propagated, no session or D feedback.
    orig = v - (t - day)
    return orig, boot - (t - day), int((~known).sum())


def pieces(v, boot):
    _, run, end, previous = v.transpose(2, 0, 1)
    assert v.shape[1:] == (8, 4)
    np.testing.assert_allclose(end[:-1], previous[1:], rtol=0, atol=1.0e-6)
    latest = np.maximum(previous, np.column_stack([boot, end[:, :7]]))
    latest[12:, 0] = np.maximum(latest[12:, 0], end[:-12, 7])
    work = end - run
    gap = run - latest
    assert gap[12:].min() >= -1e-5 and np.all(work > 0)
    return end, work, gap


def propagate(v, boot, cases):
    """Cases hold (load factor, W, residual fraction, device fraction)."""
    end, work, gap = pieces(v, boot)
    load, w, res, dev = np.transpose(cases)
    assert np.all(load > 0) and np.all((w >= 12) & (w <= 32) & (w == w.astype(int)))
    assert np.all((res >= 0) & (res <= 1)) and np.all((dev > 0) & (dev <= 1))
    w = w.astype(int)
    arr = np.broadcast_to(end[:, :, None], (*end.shape, len(cases))).copy()
    # Bootstrap the first 32 measured batches for all counterfactuals.
    # Their complete original durations are retained to avoid faster startup.
    cols = np.arange(len(cases))
    for i in range(32, len(v)):
        due = np.maximum(arr[i - w, 7, cols], boot[i] / load)
        residual = gap[i, :, None] * res
        step = work[i, :, None] * dev + residual
        for k in range(8):
            due = np.maximum(arr[i - 1, k], due) + step[k]
            arr[i, k] = due
    for j, case in enumerate(cases):
        if case == (1.0, 12, 1.0, 1.0):
            np.testing.assert_allclose(arr[:, :, j], end, rtol=0, atol=1e-5)
    return arr[:, 7, :]


def offered(x, finish, load, policy):
    mask = x[:, 11] == 1
    j = x[mask, 13].astype(int)
    c = x.copy()
    c[:, 1:5] /= load
    rest = x[mask, 3] - x[mask, 10]
    assert np.min(rest) > -1e-5
    if policy == "rescaled":
        post = rest / load
    elif policy == "unchanged":
        post = rest
    elif policy == "eager":
        post = np.zeros(len(rest))
    elif policy == "halfsec":
        post = np.minimum(rest, 0.5)
    else:
        raise ValueError(policy)
    c[mask, 10] = finish[j]
    c[mask, 3] = np.maximum(c[mask, 2], finish[j] + post)
    c[:, 4] = c[:, 3] + (x[:, 4] - x[:, 3])
    return c
