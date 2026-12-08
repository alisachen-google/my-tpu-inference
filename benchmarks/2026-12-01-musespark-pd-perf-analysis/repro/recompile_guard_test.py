import torch

print("GUARDTEST torch", torch.__version__)


def consumer(x):
    return x * 2 + 1


c = torch.compile(consumer, backend="eager", dynamic=False)
rows, k, w = 64, 256, 128
base = torch.zeros(rows, k)
c(base)  # compiled for a contiguous [rows, k] input, as the precompile does
wide = torch.zeros(rows, k + w)
view = wide[:, :k]
print("GUARDTEST strides base", base.stride(), "view", view.stride(), "view.contiguous", view.contiguous().stride())
torch.compiler.set_stance("fail_on_recompile")
for name, t in (("SAME_SHAPE_CONTIGUOUS", torch.ones(rows, k)), ("SLICE_VIEW", view), ("SLICE_CONTIGUOUS", view.contiguous())):
    try:
        c(t)
        print("GUARDTEST", name, "no recompile")
    except Exception as e:  # noqa: BLE001
        print("GUARDTEST", name, "RECOMPILE", type(e).__name__, str(e)[:160].replace("\n", " "))
