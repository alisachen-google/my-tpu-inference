"""Compare selector replay to the production ready-queue walk.
Run in a source worktree with the prompt-budget unit tests on PYTHONPATH.
"""

from pathlib import Path
from random import Random
from types import SimpleNamespace as NS

import test_decode_prompt_budget as fixture
from pp_adaptive_join import load

from pp_floor_curve import choose


def exercise(seed, count):
    gen = Random(seed)
    ops = load(Path.cwd())
    changed = 0
    covered = 0
    admitted = 0
    for i in range(count):
        budget = gen.randrange(1, 600)
        cap = gen.randrange(1, 10)
        floor = gen.randrange(1, cap + 2)
        live = gen.randrange(0, cap + 1)
        q = gen.randrange(1, 16)
        charge = gen.randrange(0, 16)
        limit = gen.randrange(0, 7)
        target = gen.choice([-1, 0, 1, 8, 40, 64, 128, 256])
        active = [fixture.request(gen.randrange(1, 100)) for _ in range(live)]
        initial = [gen.randrange(0, limit + 1) for _ in range(q)]
        lengths = [gen.randrange(1, 100) for _ in range(q)]

        def build():
            out = [fixture.request(n, str(j)) for j, n in enumerate(lengths)]
            for req, c in zip(out, initial):
                req.decode_join_bypasses = c
            return out

        actual = build()
        model = build()
        result = fixture.admit(
            active,
            actual,
            budget=budget,
            cap=cap,
            floor=floor,
            row_cost=charge,
            bypasses=limit,
            target=target,
        )[0]
        predicted = choose(
            ops, NS(), active, model, cap - live, limit, floor, budget, target, charge
        )
        chosen = [int(r.rid) for r in result]
        assert chosen == [int(r.rid) for r in predicted], (
            i,
            cap,
            live,
            floor,
            budget,
            charge,
            limit,
            target,
            initial,
            lengths,
            chosen,
            [r.rid for r in predicted],
        )
        assert len(set(chosen)) == len(chosen) <= cap - live
        assert len(chosen) >= max(0, min(cap, floor, live + q) - live)
        for j, r in enumerate(actual):
            early = chosen[: chosen.index(j)] if j in chosen else chosen
            real = initial[j] + sum(k > j for k in early)
            assert (
                r.decode_join_bypasses == real == model[j].decode_join_bypasses <= limit
            ), (i, j)
        if live < floor and q > cap - live and target > 0 and limit and live < cap:
            covered += 1
            changed += int(
                chosen[: min(cap, floor) - live] != list(range(min(cap, floor) - live))
            )
        admitted += len(result)
    print(
        "cases",
        count,
        "forced floor choices",
        covered,
        "changed first picks",
        changed,
        "admissions",
        admitted,
    )


if __name__ == "__main__":
    exercise(9211, 2400)
