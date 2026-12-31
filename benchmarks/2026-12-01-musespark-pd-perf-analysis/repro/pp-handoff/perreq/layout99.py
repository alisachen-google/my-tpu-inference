import torch


def relayout(st, case, layout):
    """Build a new address map while preserving the payload at each logical page."""
    count = st.pf.numel()
    assert st.pps == 4098 and count == case.n_req * st.pps
    identity = torch.arange(count + 1, dtype=torch.long)
    prior = st.pf.to(torch.long)
    assert torch.equal(prior.sort().values, identity[1:])
    if layout == "fragmented":
        current = prior.clone()
    elif layout in ("mixed", "continuous"):
        current = identity[1:].clone()
        if layout == "mixed":
            g = torch.Generator().manual_seed(4517)
            rows = current.view(case.n_req, st.pps)
            left = torch.rand((case.n_req, st.pps // 4), generator=g) >= 0.72
            mask = torch.zeros_like(rows, dtype=torch.bool)
            mask[:, : 4 * left.shape[1]] = left.repeat_interleave(4, dim=1)
            shuffled = rows[mask]
            rows[mask] = shuffled[torch.randperm(len(shuffled), generator=g)]
    else:
        raise ValueError(layout)
    assert torch.equal(current.sort().values, identity[1:])
    sources = identity.clone()
    sources[current] = prior
    assert torch.equal(sources[current], prior)
    st.pf.copy_(current)
    possible = joined = 0
    for j, context in enumerate(case.ctx):
        # Through full prompt chunks, omitting the prologue and partial refills.
        groups = max(0, (context // 1024 - 32) // 12) * 12
        start = j * st.pps + 128
        chunks = current[start : start + 4 * groups].reshape(groups, 4)
        possible += groups
        joined += int(torch.all(torch.diff(chunks, dim=1) == 1, dim=1).sum())
    return sources, [possible, joined]


def layout_pool(seed, pages, sources):
    # Read the seed modulo its repeated block. Row zero still names the sink.
    assert len(sources) == pages
    index = sources.remainder(seed.shape[0])
    return seed.view(torch.uint8).index_select(0, index).view(seed.dtype)
