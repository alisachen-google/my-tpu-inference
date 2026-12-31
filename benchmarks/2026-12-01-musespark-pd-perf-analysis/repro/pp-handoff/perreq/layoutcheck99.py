from types import SimpleNamespace as NS

import torch

from layout99 import layout_pool, relayout

sets = [(150000,) * 4, (224000, 189000, 65500, 412000), (150000,) * 3, (4096,) * 4]
torch.set_num_threads(1)
for lengths in sets:
    n = len(lengths)
    pps = 4098
    init = (
        torch.randperm(n * pps, generator=torch.Generator().manual_seed(801)).to(
            torch.int32
        )
        + 1
    )
    seed = (
        torch.linspace(-32.0, 32.0, 17 * 4 * 16 * 4 * 4)
        .reshape(17, 4, 16, 4, 4)
        .to(torch.float8_e4m3fn)
    )
    for mode in ["fragmented", "mixed", "continuous"]:
        st = NS(pps=pps, pf=init.clone())
        case = NS(n_req=n, ctx=lengths)
        sources, counts = relayout(st, case, mode)
        pool = layout_pool(seed, len(sources), sources)
        assert pool.dtype == seed.dtype
        assert torch.equal(
            pool.view(torch.uint8)[st.pf.long()],
            seed.view(torch.uint8)[init.long() % 17],
        )
        assert torch.equal(pool.view(torch.uint8)[0], seed.view(torch.uint8)[0])
        if mode == "fragmented":
            assert (st.pf == init).all()
        if mode == "continuous":
            assert counts[0] == counts[1]
        print(mode, counts)
print("layout OK")
