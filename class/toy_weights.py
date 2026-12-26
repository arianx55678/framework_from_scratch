"""
測試用的小 GPT-2 權重（不是真的模型，只是固定的假數字）。
用固定的亂數產生器，所以每次產生的權重都一樣，可以拿來對答案。
"""
from Tensor import Tensor


def make_toy_weights(vocab=6, hidden=4, max_pos=8, n_layer=2, seed=17) -> dict[str, Tensor]:
    state = [seed]

    def rnd() -> float:
        # 線性同餘產生器：固定 seed 就會得到固定的數列，數值落在 -1 ~ 1
        state[0] = (state[0] * 1103515245 + 12345) % (2 ** 31)
        return round((state[0] % 2001) / 1000 - 1, 3)

    def T(*shape) -> Tensor:
        n = 1
        for s in shape:
            n *= s
        return Tensor([rnd() for _ in range(n)], shape)

    w = {
        "wte.weight": T(vocab, hidden),
        "wpe.weight": T(max_pos, hidden),
        "ln_f.weight": T(hidden),
        "ln_f.bias": T(hidden),
    }
    for i in range(n_layer):
        p = f"h.{i}"
        w[f"{p}.ln_1.weight"] = T(hidden)
        w[f"{p}.ln_1.bias"] = T(hidden)
        w[f"{p}.attn.c_attn.weight"] = T(hidden, 3 * hidden)
        w[f"{p}.attn.c_attn.bias"] = T(3 * hidden)
        w[f"{p}.attn.c_proj.weight"] = T(hidden, hidden)
        w[f"{p}.attn.c_proj.bias"] = T(hidden)
        w[f"{p}.ln_2.weight"] = T(hidden)
        w[f"{p}.ln_2.bias"] = T(hidden)
        w[f"{p}.mlp.c_fc.weight"] = T(hidden, 4 * hidden)
        w[f"{p}.mlp.c_fc.bias"] = T(4 * hidden)
        w[f"{p}.mlp.c_proj.weight"] = T(4 * hidden, hidden)
        w[f"{p}.mlp.c_proj.bias"] = T(hidden)
    return w
