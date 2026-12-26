import math
from operator import matmul
from typing import Callable

from Tensor import Tensor, numel


def linear(x: Tensor, weights: dict[str, Tensor], prefix) -> Tensor:
    W = weights[f"{prefix}.weight"]
    b = weights[f"{prefix}.bias"]

    return x.matmul(W) + b


def apply(t: Tensor, f: Callable) -> Tensor:
    """ 把tensor每筆資料根據f做運算"""

    """ deepcopy太慢 """
    # out: Tensor = deepcopy(t)
    # for idx, n in enumerate(t.data):
    #     out.data[idx] = f(n)
    # return out

    out: Tensor = Tensor([0] * numel(t.shape), t.shape)
    out.stride = t.stride
    for idx, n in enumerate(t.data):
        out.data[idx] = f(n)
    return out


def gelu(t: Tensor):
    """
    激勵函數。
    權重和輸入算完之後，要做彎折。
    不彎折的話，所有輸出層疊加的結果依然是線性的，但我不希望進來參與的函數都有封閉性，這樣複雜度不會變高，越難解釋各種資料
    對每層結果做彎折可幫助後續變複雜，可解釋更多東西
    """
    f = lambda n: n * 0.5 * (1 + math.tanh(math.sqrt(2 / math.pi) * (n + 0.044715 * n ** 3)))
    return apply(t, f)


def layernorm(x: Tensor, weights: dict[str, Tensor], prefix: str):
    means: list[float] = []
    vars: list[float] = []
    # shape: (token, hidden size)
    for i in range(x.shape[0]):
        local_x_square = 0  # 用來算var
        local_sum = 0
        for j in range(x.shape[1]):
            local_sum += x[i, j]
            local_x_square += math.pow(x[i, j], 2)

        means.append(local_sum / x.shape[1])

        # var = (x² 的平均) - (x 的平均)²
        vars.append(
            local_x_square / x.shape[1] - math.pow(local_sum / x.shape[1], 2)
        )

    eps = 1e-5
    out = Tensor([0] * numel(x.shape), x.shape)
    out.stride = x.stride
    for i in range(x.shape[0]):
        # i = index of token
        # j = index of hidden dim
        for j in range(x.shape[1]):
            out[i, j] = (x[i, j] - means[i]) / math.sqrt(vars[i] + eps)

    w: Tensor = weights[f"{prefix}.weight"]
    b: Tensor = weights[f"{prefix}.bias"]
    return out * w + b


def row_sum(t: Tensor) -> list[float]:
    result: list[float] = []
    # shape(token 數, hidden size)
    for i in range(t.shape[0]):
        local_sum = 0
        for j in range(t.shape[1]):
            local_sum += t[i, j]
        result.append(local_sum)

    return result


def row_max(t: Tensor) -> list[float]:
    result: list[float] = []
    # shape(token數量, hidden size)
    for i in range(t.shape[0]):
        local_max = t[i, 0]  # 隨便一個數
        for j in range(1, t.shape[1]):
            if t[i, j] > local_max:
                local_max = t[i, j]

        result.append(local_max)

    return result


def softmax(x: Tensor) -> Tensor:
    out = Tensor([0] * numel(x.shape), x.shape)
    out.stride = x.stride

    r_max = row_max(x)

    # shape(token數, hidden size)
    for i in range(x.shape[0]):
        bottom_number = 0
        for j in range(x.shape[1]):
            bottom_number += math.exp(x[i, j] - r_max[i])
        for j in range(x.shape[1]):
            out[i, j] = math.exp(x[i, j] - r_max[i]) / bottom_number

    return out


def causal_mask(T: Tensor) -> Tensor:
    """
    讓模型看不到未來的Token

    回傳 shape (T, T) 的遮罩：
    j <= i 的位置是 0，j > i 的位置是 -inf

    i == 列
    j == 欄位
    """
    out = Tensor([0] * numel(T.shape), T.shape)
    out.stride = T.stride

    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            if j <= i:
                out[i, j] = 0
            else:
                out[i, j] = -math.inf

    return out


def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """
    self-attention
    shape = (Token 數, hidden size)

    Q dot K 給出一張table，表示出token 跟 token 之間，相關的程度。（例如「毛絨的」 「動物」）
    """
    T = q.shape[0]  # 有幾個token
    d = q.shape[1]  # hidden size

    f = lambda n: n / math.sqrt(d)
    QKT = q.matmul(k.transpose(0, 1))  # Q dot K
    M = causal_mask(QKT)
    attention_matrix = softmax(
        apply(QKT, f) + M
    )
    return attention_matrix.matmul(v)


def get_head(t: Tensor, h: int, head_dim: int):
    """
    t -> 原本的大Tensor，shape = (token數, hidden_size)
    h -> 要拿第幾個head
    head_dim -> head裡面幾個元素
    """
    new_shape = (t.shape[0], head_dim)  # shape = (token數, head_dim)
    offset = head_dim * h * t.stride[1] + t.offset

    out = Tensor([0] * numel(new_shape), new_shape)
    out.data = t.data
    out.offset = offset
    out.stride = t.stride  # out Tensor 資料排放順序必須和原本的t一樣

    return out


def multi_head_attention(q: Tensor, k: Tensor, v: Tensor, n_head: int) -> Tensor:
    """
    q, k, v: shape (seq_len, hidden_size)
    回傳:    shape (seq_len, hidden_size)
    每個頭的 head_dim = hidden_size / n_head

    attention table 可以看出各個token之間的關係度
    但最初「毛絨的」和「動物」之間的強關係，可能在文本中其他地方不強，例如「動物」之後和「睡覺」有關，毛絨可能關係就不大
    general 的說法是，不同的head，在乎的東西不同，單個head只能做很淺的關係分配，outcome一定不好
    """

    out = Tensor([0] * numel(q.shape), q.shape)

    list_head_out: list[Tensor] = []
    head_dim: int = q.shape[1] // n_head
    for i in range(n_head):
        head_q = get_head(q, i, head_dim)
        head_k = get_head(k, i, head_dim)
        head_v = get_head(v, i, head_dim)
        head_out = attention(head_q, head_k, head_v)
        list_head_out.append(head_out)

    for i in range(q.shape[0]):  # 第幾個 token
        for j in range(n_head):  # 第幾個 head
            head_tensor = list_head_out[j]  # shape = (token, element)
            for k in range(head_dim):  # 在head中第幾個元素
                idx = j * head_dim + k
                out[i, idx] = head_tensor[i, k]

    return out


def split_qkv(qkv: Tensor, hidden_size: int) -> tuple[Tensor, Tensor, Tensor]:
    """
    輸入shape = (token數, hidden_size * 3)
    """
    assert qkv.shape[1] / 3 == hidden_size

    # out_shape: tuple = (qkv.shape[0], hidden_size)
    #
    #
    # # q = Tensor([0] * numel(out_shape), out_shape)
    # # q.stride = qkv.stride
    # # q.data = qkv.data
    # # q.offset = 0
    # #
    # # k = Tensor([0] * numel(out_shape), out_shape)
    # # k.stride = qkv.stride
    # # k.data = qkv.data
    # # k.offset = qkv.shape[1] // 3
    # #
    # # v = Tensor([0] * numel(out_shape), out_shape)
    # # v.stride = qkv.stride
    # # v.data = qkv.data
    # # v.offset =  qkv.shape[1] // 3 * 2

    return get_head(qkv, 0, hidden_size), get_head(qkv, 1, hidden_size), get_head(qkv, 2, hidden_size)


def attn_block(x: Tensor, weights: dict[str, Tensor], prefix: str, n_head: int) -> Tensor:
    """
        attn shape = (Token數, hidden_size)
        c_proj shape = (hidden_size, hidden_size)

        attn @ c_proj 用意是，為了得出每個head對 token 的影響
        因為multi_head_attention得出來的delta x = [token* head0, t * h1, t * h2 ....]
        但我需要知道每個head 對 token 影響有多少，所以 attn @ c_proj 得出 [a*t0h0 + b*t0h1 + c*t0h2 + d*t0h3,
                                                                    e*t0h0 + f*t0h1 + g*t0h2 + h*t0h3....]
    """
    QKV: Tensor = linear(x, weights, f"{prefix}.c_attn")  # qkv在同一包裡面
    Q, K, V = split_qkv(QKV, x.shape[1])
    attn = multi_head_attention(Q, K, V, n_head)

    return linear(attn, weights, f"{prefix}.c_proj")


def mlp_block(x: Tensor, weights: dict[str, Tensor], prefix: str) -> Tensor:
    a = gelu(linear(x, weights, f"{prefix}.c_fc"))
    return linear(a, weights, f"{prefix}.c_proj")


def transformer_block(x: Tensor, weights: dict[str, Tensor], prefix: str, n_head: int) -> Tensor:
    ln1_layernorm = layernorm(x, weights, f"{prefix}.ln_1")
    ln1_attn = attn_block(ln1_layernorm, weights, f"{prefix}.attn", n_head)

    ln2_layernorm = layernorm(x + ln1_attn, weights, f"{prefix}.ln_2")
    ln2_mlp = mlp_block(ln2_layernorm, weights, f"{prefix}.mlp")

    return x + ln1_attn + ln2_mlp


def embedding(tokens: list[int], weights: dict[str, Tensor]) -> Tensor:
    """
    tokens = list of token
    weights["wte.weight"]：shape (vocab_size(字典裡共有幾個vocab), hidden_size)，第 i 列 = token i 的向量。token_id -> token
    weights["wpe.weight"]：shape (模型token最大數量, hidden_size)

    為了讓模型分辨token的順序(例如Dog eat cat和cat eat dog)，所以加入wpe(word position embedding)。
    假如token of dog在句子中的第0位，那token of dog 就要加上wpe[0]，這樣模型才知道他位置在哪

    輸出 shape = (token數, hidden_size)
    """
    hidden_len: int = weights["wte.weight"].shape[1]

    out_shape: tuple = (len(tokens), hidden_len)
    out: Tensor = Tensor([0] * numel(out_shape), out_shape)

    raw_tensor: Tensor = weights["wte.weight"]
    wpe_tensor: Tensor = weights["wpe.weight"]
    for tok_idx, token_id in enumerate(tokens):
        # 找第 tok_idx 行 的raw_token
        for i in range(hidden_len):
            out[tok_idx, i] = raw_tensor[token_id, i] + wpe_tensor[tok_idx, i]

    return out


def gpt2_forward(tokens: list[int], weights: dict[str, Tensor], n_layer: int, n_head: int) -> Tensor:
    """
    給一串token，給出一個table，表示下一個token最高機率是哪一個
    透過內積weights，分數高的代表下一個字是這個字的機會更高
    """
    wte: Tensor = weights["wte.weight"]  # shape = (vocab_size, hidden_size)
    embedding_tensor: Tensor = embedding(tokens, weights)

    for layer in range(n_layer):
        embedding_tensor = transformer_block(embedding_tensor, weights, f"h.{layer}", n_head)

    embedding_tensor = layernorm(embedding_tensor, weights, "ln_f")

    dot_table: Tensor = embedding_tensor.matmul(wte.transpose(0, 1))  # shape(seq_len(共輸入幾個token), vocab_size)

    return dot_table

    # out_shape: tuple = (len(tokens), weights["wte.weight"].shape[1])
    # out: Tensor = Tensor([0] * numel(out_shape), out_shape)
    #
    # # for i in range(dot_table.shape[0]):
    # #     max_point = -math.inf  # 內機分數
    # #     wte_row = None
    # #     for j in range(dot_table.shape[1]):
    # #         if dot_table[i, j] > max_point:
    # #             max_point = dot_table[i, j]
    # #             wte_row = j
    # #
    # #     # 把 wte 第j列寫入out Tensor
    # #     for h in range(weights["wte.weight"].shape[1]):
    # #         out[i, h] = wte[wte_row, h]
    #
    # return out

def load_gpt2_weights() -> dict[str, Tensor]:
    """
    從 Hugging Face 載入 GPT-2 small 的權重，轉成自己的 Tensor
    """
    from transformers import GPT2LMHeadModel

    sd = GPT2LMHeadModel.from_pretrained("gpt2").state_dict()

    weights: dict[str, Tensor] = {}
    for name, t in sd.items():
        if name == "lm_head.weight":
            continue
        if name.endswith(".attn.bias") or name.endswith(".attn.masked_bias"):
            continue

        key = name.removeprefix("transformer.") # 因為我codebase裡的weight沒有transformer開頭
        weights[key] = Tensor(t.detach().flatten().tolist(), tuple(t.shape))

    return weights


if __name__ == "__main__":
    weights = {
        "wte.weight": Tensor([0.1, 0.2, 1, 0, 0, 1, 2, -1, -1, 3], (5, 2)),
        "wpe.weight": Tensor([0, 0, 1, 0, 0, 1, 0.5, 0.5], (4, 2)),
        "h.0.ln_1.weight": Tensor([1, 1], (2,)),
        "h.0.ln_1.bias": Tensor([0, 0], (2,)),
        "h.0.attn.c_attn.weight": Tensor(
            [1, 0, 1, 0, 1, 2,
             0, 1, 0, 1, 3, 4], (2, 6)
            ),
        "h.0.attn.c_attn.bias": Tensor([0] * 6, (6,)),
        "h.0.attn.c_proj.weight": Tensor([1, 0, 0, 1], (2, 2)),
        "h.0.attn.c_proj.bias": Tensor([0.5, -0.5], (2,)),
        "h.0.ln_2.weight": Tensor([2, 0.5], (2,)),
        "h.0.ln_2.bias": Tensor([0, 1], (2,)),
        "h.0.mlp.c_fc.weight": Tensor(
            [1, 0, 1, -1, 0.5, 0, 2, 1,
             0, 1, 1, 1, 0, -1, 0, 1], (2, 8)
            ),
        "h.0.mlp.c_fc.bias": Tensor([0] * 8, (8,)),
        "h.0.mlp.c_proj.weight": Tensor(
            [1, 0, 0, 1, 1, 0, 0, 1,
             1, 0, 0, 1, 1, 0, 0, 1], (8, 2)
            ),
        "h.0.mlp.c_proj.bias": Tensor([0.1, -0.1], (2,)),
        "ln_f.weight": Tensor([1, 2], (2,)),
        "ln_f.bias": Tensor([0, 0.5], (2,)),
    }
    logits = gpt2_forward([1, 4, 2], weights, n_layer=1, n_head=2)
    print(logits.shape)
    print([round(a, 4) for a in logits.data])
    # (3, 5)
    # [-0.2, 1.0, -1.5, 3.5, -5.5, 0.4, -1.0, 2.5, -4.5, 8.5, 0.4, -1.0, 2.5, -4.5, 8.5]
