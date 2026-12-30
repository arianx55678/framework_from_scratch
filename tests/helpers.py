from Tensor import Tensor, numel


def to_list(t: Tensor):
    """Read a 1-D or 2-D tensor through __getitem__ (so offset/stride are respected)."""
    if len(t.shape) == 1:
        return [t[(i,)] for i in range(t.shape[0])]
    return [[t[i, j] for j in range(t.shape[1])] for i in range(t.shape[0])]


def view(base: Tensor, shape, stride, offset) -> Tensor:
    """Build a view on base.data without copying."""
    out = Tensor([0] * numel(shape), shape)
    out.data = base.data
    out.stride = stride
    out.offset = offset
    return out
