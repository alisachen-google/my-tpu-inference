import random
import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location('budget_test',Path.cwd()/'test/registered/unit/disaggregation/test_decode_prompt_budget.py')
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)
lengths = json.loads(Path(__file__).with_name('joinbudget-lengths.json').read_text())


def make(tokens, index, state, output):
    return SimpleNamespace(
        rid='user'+str(index), origin_input_ids=range(tokens), output_ids=range(output),
        kv=SimpleNamespace(restore_done_event=None if not state else object(), kv_committed_len=None),
        init_next_round_input=Mock())


def test_repeated_choices_independent_of_pending_output():
    rng = random.Random(502013)
    blocked = joins = restores = total = 0
    for cap, floor, limit in [(12,10,2_000_000),(12,10,1_360_000),(12,6,800_000),(12,10,0),(8,10,1)]:
        for _ in range(240):
            nr = rng.randint(0,cap)
            n = rng.randint(1,14)
            work = rng.choices(lengths,k=nr)
            sizes = rng.choices(lengths,k=n)
            state = rng.choices([0,1,2],k=n)
            ready = [i for i in range(n) if state[i]!=2]
            room = cap - nr
            # Longest ready prefix that fits. Always permit the floor.
            lengths_ok = [k for k in range(min(room,len(ready))+1)
                       if k==0 or nr+k<=max(1,floor) or limit==0
                       or sum(work)+sum(sizes[i] for i in ready[:k])<=limit]
            reference = ready[:max(lengths_ok)]
            if len(reference)<min(room,len(ready)): blocked += 1
            if nr==0 and ready: assert reference
            joins+=len(reference)
            restores+=sum(state[i]==1 for i in reference)
            total+=1
            for rank in range(2):
                running = [make(t,i+100,0,100+rank*3) for i,t in enumerate(work)]
                queue = [make(t,i,state[i],0) for i,t in enumerate(sizes)]
                users,restore,retire=budget.admit(running,queue,cap=cap,budget=limit,floor=floor,
                    ready={id(queue[i]) for i in ready if state[i]})
                assert list(map(id,users))==[id(queue[i]) for i in reference]
                assert [id(c.args[0]) for c in restore.call_args_list]==[id(queue[i]) for i in reference if state[i]==1]
                assert not retire.called
                for i,r in enumerate(queue):
                    assert r.init_next_round_input.call_count==int(i in reference)
    print('checked',total,'pairs, blocked',blocked,'joins',joins,'completed restores',restores)
