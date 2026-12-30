import math
import unittest

import nn
from Tensor import Tensor, numel
from toy_weights import make_toy_weights
from helpers import to_list, view

N_LAYER, N_HEAD = 2, 2


def close(test, got, want, tol=1e-6):
    """Compare nested lists of floats."""
    if isinstance(want, list):
        test.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            close(test, g, w, tol)
    else:
        test.assertAlmostEqual(got, want, delta=tol)


# ---- pure-python references (lists only, no Tensor) ----

def ref_matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def ref_softmax_row(r):
    m = max(r)
    e = [math.exp(x - m) for x in r]
    s = sum(e)
    return [x / s for x in e]


def ref_attention(q, k, v, causal=True):
    d = len(q[0])
    kt = [list(col) for col in zip(*k)]
    s = ref_matmul(q, kt)
    out_rows = []
    for i, row in enumerate(s):
        row = [x / math.sqrt(d) for x in row]
        if causal:
            row = [x if j <= i else -math.inf for j, x in enumerate(row)]
        out_rows.append(ref_softmax_row(row))
    return ref_matmul(out_rows, v)


class TestElementwise(unittest.TestCase):
    def test_linear(self):
        x = Tensor([1, 2], (1, 2))
        w = {"p.weight": Tensor([1, 2, 3, 4], (2, 2)), "p.bias": Tensor([10, 20], (2,))}
        self.assertEqual(to_list(nn.linear(x, w, "p")), [[17, 30]])

    def test_apply(self):
        t = Tensor([1, 2, 3, 4], (2, 2))
        out = nn.apply(t, lambda n: n * 2)
        self.assertEqual(to_list(out), [[2, 4], [6, 8]])
        self.assertEqual(t.data, [1, 2, 3, 4])

    def test_gelu(self):
        out = nn.gelu(Tensor([0.0, 1.0, -1.0], (1, 3)))
        close(self, to_list(out), [[0.0, 0.841192, -0.158808]])


class TestRowOps(unittest.TestCase):
    def test_row_sum(self):
        self.assertEqual(nn.row_sum(Tensor([1, 2, 3, 4, 5, 6], (2, 3))), [6, 15])

    def test_row_max(self):
        self.assertEqual(nn.row_max(Tensor([1, 9, 3, -4, -5, -2], (2, 3))), [9, -2])

    def test_softmax_known(self):
        out = nn.softmax(Tensor([0.0, math.log(2)], (1, 2)))
        close(self, to_list(out), [[1 / 3, 2 / 3]])

    def test_softmax_rows_sum_to_one(self):
        out = nn.softmax(Tensor([1.0, 2.0, 3.0, -1.0, 0.0, 5.0], (2, 3)))
        for s in nn.row_sum(out):
            self.assertAlmostEqual(s, 1.0)

    def test_softmax_large_values_stable(self):
        out = nn.softmax(Tensor([1000.0, 1000.0], (1, 2)))
        close(self, to_list(out), [[0.5, 0.5]])

    def test_softmax_neg_inf_is_zero(self):
        out = nn.softmax(Tensor([0.0, -math.inf], (1, 2)))
        close(self, to_list(out), [[1.0, 0.0]])


class TestLayernorm(unittest.TestCase):
    def test_standardizes_each_row(self):
        w = {"ln.weight": Tensor([1.0] * 4, (4,)), "ln.bias": Tensor([0.0] * 4, (4,))}
        out = to_list(nn.layernorm(Tensor([1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 2.0, 6.0], (2, 4)), w, "ln"))
        for row in out:
            mean = sum(row) / 4
            var = sum((x - mean) ** 2 for x in row) / 4
            self.assertAlmostEqual(mean, 0.0)
            self.assertAlmostEqual(var, 1.0, delta=1e-4)

    def test_weight_and_bias(self):
        w = {"ln.weight": Tensor([2.0, 2.0], (2,)), "ln.bias": Tensor([1.0, 1.0], (2,))}
        out = to_list(nn.layernorm(Tensor([0.0, 2.0], (1, 2)), w, "ln"))
        close(self, out, [[-1.0, 3.0]], tol=1e-4)


class TestMaskAndAttention(unittest.TestCase):
    def test_causal_mask(self):
        m = to_list(nn.causal_mask(Tensor([0] * 9, (3, 3))))
        inf = -math.inf
        self.assertEqual(m, [[0, inf, inf], [0, 0, inf], [0, 0, 0]])

    def test_causal_mask_disabled(self):
        m = to_list(nn.causal_mask(Tensor([0] * 4, (1, 4)), False))
        self.assertEqual(m, [[0, 0, 0, 0]])

    def test_attention_matches_reference(self):
        q = [[0.1, 0.2], [0.3, -0.1], [0.5, 0.4]]
        k = [[0.2, 0.1], [-0.3, 0.4], [0.1, 0.1]]
        v = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        T = lambda rows: Tensor([x for r in rows for x in r], (len(rows), len(rows[0])))
        out = nn.attention(T(q), T(k), T(v))
        close(self, to_list(out), ref_attention(q, k, v))

    def test_attention_first_token_only_sees_itself(self):
        q = Tensor([1.0, 0.0, 0.0, 1.0], (2, 2))
        v = Tensor([7.0, 8.0, 9.0, 10.0], (2, 2))
        out = to_list(nn.attention(q, q, v))
        close(self, out[0], [7.0, 8.0])

    def test_attention_decode_no_mask(self):
        q = [[0.3, -0.2]]
        k = [[0.2, 0.1], [-0.3, 0.4], [0.1, 0.1]]
        v = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        T = lambda rows: Tensor([x for r in rows for x in r], (len(rows), len(rows[0])))
        out = nn.attention(T(q), T(k), T(v), False)
        close(self, to_list(out), ref_attention(q, k, v, causal=False))


class TestViews(unittest.TestCase):
    def test_get_head(self):
        t = Tensor(list(range(8)), (2, 4))
        h1 = nn.get_head(t, 1, 2)
        self.assertEqual(h1.shape, (2, 2))
        self.assertEqual(to_list(h1), [[2, 3], [6, 7]])
        self.assertIs(h1.data, t.data)

    def test_get_head_of_view(self):
        base = Tensor(list(range(24)), (2, 12))
        k = view(base, (2, 4), (12, 1), 4)
        self.assertEqual(to_list(nn.get_head(k, 1, 2)), [[6, 7], [18, 19]])

    def test_get_row(self):
        t = Tensor(list(range(8)), (2, 4))
        self.assertEqual(to_list(nn.get_row(t, 1, 4)), [[4, 5, 6, 7]])

    def test_get_row_of_view(self):
        base = Tensor(list(range(24)), (2, 12))
        k = view(base, (2, 4), (12, 1), 4)
        self.assertEqual(to_list(nn.get_row(k, 1, 4)), [[16, 17, 18, 19]])

    def test_split_qkv(self):
        qkv = Tensor(list(range(12)), (2, 6))
        q, k, v = nn.split_qkv(qkv, 2)
        self.assertEqual(to_list(q), [[0, 1], [6, 7]])
        self.assertEqual(to_list(k), [[2, 3], [8, 9]])
        self.assertEqual(to_list(v), [[4, 5], [10, 11]])


class TestMultiHead(unittest.TestCase):
    q = [[0.1, 0.2, -0.3, 0.4], [0.5, -0.1, 0.2, 0.0], [0.3, 0.3, 0.1, -0.2]]
    k = [[0.2, 0.1, 0.0, 0.3], [-0.3, 0.4, 0.2, 0.1], [0.1, 0.1, -0.4, 0.2]]
    v = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 1.0, 2.0, 3.0]]

    def T(self, rows):
        return Tensor([x for r in rows for x in r], (len(rows), len(rows[0])))

    def test_one_head_equals_attention(self):
        out = nn.multi_head_attention(self.T(self.q), self.T(self.k), self.T(self.v), 1)
        close(self, to_list(out), ref_attention(self.q, self.k, self.v))

    def test_two_heads(self):
        out = to_list(nn.multi_head_attention(self.T(self.q), self.T(self.k), self.T(self.v), 2))
        cut = lambda rows, a, b: [r[a:b] for r in rows]
        h0 = ref_attention(cut(self.q, 0, 2), cut(self.k, 0, 2), cut(self.v, 0, 2))
        h1 = ref_attention(cut(self.q, 2, 4), cut(self.k, 2, 4), cut(self.v, 2, 4))
        want = [a + b for a, b in zip(h0, h1)]
        close(self, out, want)


class TestBlocks(unittest.TestCase):
    def setUp(self):
        self.w = make_toy_weights()
        self.x = nn.embedding([1, 3, 5], self.w)

    def test_attn_block_shape(self):
        out = nn.attn_block(self.x, self.w, "h.0.attn", N_HEAD)
        self.assertEqual(out.shape, (3, 4))

    def test_mlp_block_shape(self):
        out = nn.mlp_block(self.x, self.w, "h.0.mlp")
        self.assertEqual(out.shape, (3, 4))

    def test_transformer_block_shape(self):
        out = nn.transformer_block(self.x, self.w, "h.0", N_HEAD)
        self.assertEqual(out.shape, (3, 4))

    def test_mlp_rows_are_independent(self):
        full = to_list(nn.mlp_block(self.x, self.w, "h.0.mlp"))
        x1 = nn.embedding([(1, 3)], self.w)
        one_at_pos1 = to_list(nn.mlp_block(x1, self.w, "h.0.mlp"))
        close(self, one_at_pos1[0], full[1])


class TestEmbedding(unittest.TestCase):
    def setUp(self):
        self.w = make_toy_weights()
        self.wte = self.w["wte.weight"]
        self.wpe = self.w["wpe.weight"]

    def test_values(self):
        out = to_list(nn.embedding([2, 5], self.w))
        for pos, tok in enumerate([2, 5]):
            want = [self.wte[tok, i] + self.wpe[pos, i] for i in range(4)]
            close(self, out[pos], want)

    def test_tuple_uses_given_position(self):
        out = to_list(nn.embedding([(3, 5)], self.w))
        want = [self.wte[5, i] + self.wpe[3, i] for i in range(4)]
        self.assertEqual(len(out), 1)
        close(self, out[0], want)


class TestForward(unittest.TestCase):
    def setUp(self):
        self.w = make_toy_weights()

    def test_shape(self):
        out = nn.gpt2_forward([1, 3, 5], self.w, N_LAYER, N_HEAD)
        self.assertEqual(out.shape, (3, 6))

    def test_causal(self):
        a = to_list(nn.gpt2_forward([1, 3], self.w, N_LAYER, N_HEAD))
        b = to_list(nn.gpt2_forward([1, 3, 5], self.w, N_LAYER, N_HEAD))
        close(self, b[:2], a)

    def test_cached_decode_matches_full(self):
        toks = [1, 3, 5, 1]
        full = to_list(nn.gpt2_forward(toks, self.w, N_LAYER, N_HEAD))
        caches = [{"k": Tensor([], (0, 4)), "v": Tensor([], (0, 4))} for _ in range(N_LAYER)]
        pre = to_list(nn.gpt2_forward([(i, t) for i, t in enumerate(toks[:3])], self.w, N_LAYER, N_HEAD, caches=caches))
        close(self, pre, full[:3])
        for c in caches:
            self.assertEqual(tuple(c["k"].shape), (3, 4))
        dec = to_list(nn.gpt2_forward([(3, toks[3])], self.w, N_LAYER, N_HEAD, caches=caches))
        close(self, dec[0], full[3])
        for c in caches:
            self.assertEqual(tuple(c["k"].shape), (4, 4))
            self.assertEqual(len(c["k"].data), 16)


class TestConcat(unittest.TestCase):
    def test_append_rows(self):
        c = Tensor([], (0, 4))
        nn.concat(c, Tensor([1, 2, 3, 4], (1, 4)))
        nn.concat(c, Tensor([5, 6, 7, 8], (1, 4)))
        self.assertEqual(tuple(c.shape), (2, 4))
        self.assertEqual(c.data, [1, 2, 3, 4, 5, 6, 7, 8])

    def test_append_view_row(self):
        base = Tensor(list(range(24)), (2, 12))
        k = view(base, (2, 4), (12, 1), 4)
        c = Tensor([], (0, 4))
        nn.concat(c, nn.get_row(k, 1, 4))
        self.assertEqual(c.data, [16, 17, 18, 19])
        self.assertEqual(base.data, list(range(24)))

    def test_cache_stays_contiguous(self):
        c = Tensor([], (0, 4))
        nn.concat(c, Tensor([1, 2, 3, 4], (1, 4)))
        self.assertEqual(c.stride, (4, 1))
        self.assertEqual(c.offset, 0)


class TestGenerate(unittest.TestCase):
    cases = [([1, 3], 5, [1, 3, 5, 1, 4, 1, 1]), ([0, 2, 4], 4, [0, 2, 4, 2, 4, 1, 1])]

    def setUp(self):
        self.w = make_toy_weights()

    def test_generate(self):
        for prompt, n, want in self.cases:
            self.assertEqual(nn.generate(prompt, self.w, N_LAYER, N_HEAD, n), want)

    def test_generate_cached(self):
        for prompt, n, want in self.cases:
            self.assertEqual(nn.generate_cached(prompt, self.w, N_LAYER, N_HEAD, n), want)

    def test_cached_equals_uncached(self):
        for prompt in ([5], [2, 2], [4, 0, 1, 3]):
            a = nn.generate(prompt, self.w, N_LAYER, N_HEAD, 3)
            b = nn.generate_cached(prompt, self.w, N_LAYER, N_HEAD, 3)
            self.assertEqual(a, b)

    def test_prompt_not_modified(self):
        for fn in (nn.generate, nn.generate_cached):
            p = [1, 3]
            fn(p, self.w, N_LAYER, N_HEAD, 3)
            self.assertEqual(p, [1, 3])

    def test_cached_positions_processed(self):
        count = [0]
        orig = nn.embedding

        def counting(tokens, weights):
            count[0] += len(tokens)
            return orig(tokens, weights)

        nn.embedding = counting
        try:
            nn.generate_cached([1, 3], self.w, N_LAYER, N_HEAD, 5)
        finally:
            nn.embedding = orig
        self.assertEqual(count[0], 6)


if __name__ == "__main__":
    unittest.main()
