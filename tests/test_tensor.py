import unittest

from Tensor import Tensor, compute_stride, numel, all_indices
from helpers import to_list, view


class TestHelpers(unittest.TestCase):
    def test_compute_stride(self):
        self.assertEqual(compute_stride(()), ())
        self.assertEqual(compute_stride((3,)), (1,))
        self.assertEqual(compute_stride((2, 3)), (3, 1))
        self.assertEqual(compute_stride((2, 3, 4)), (12, 4, 1))

    def test_numel(self):
        self.assertEqual(numel(()), 1)
        self.assertEqual(numel((2, 3)), 6)
        self.assertEqual(numel((0, 4)), 0)

    def test_all_indices(self):
        self.assertEqual(all_indices((2, 2)), [(0, 0), (0, 1), (1, 0), (1, 1)])
        self.assertEqual(all_indices(()), [()])


class TestTensorBasics(unittest.TestCase):
    def test_init_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            Tensor([1, 2, 3], (2, 2))

    def test_empty_tensor(self):
        t = Tensor([], (0, 4))
        self.assertEqual(t.stride, (4, 1))
        self.assertEqual(t.data, [])

    def test_getitem_setitem(self):
        t = Tensor([0, 1, 2, 3, 4, 5], (2, 3))
        self.assertEqual(t[1, 2], 5)
        t[0, 1] = 9
        self.assertEqual(t.data, [0, 9, 2, 3, 4, 5])

    def test_getitem_respects_offset(self):
        base = Tensor(list(range(8)), (2, 4))
        v = view(base, (2, 2), (4, 1), 2)  # columns 2..3
        self.assertEqual(to_list(v), [[2, 3], [6, 7]])

    def test_is_contiguous(self):
        t = Tensor(list(range(6)), (2, 3))
        self.assertTrue(t.is_contiguous())
        self.assertFalse(t.transpose(0, 1).is_contiguous())


class TestAddMul(unittest.TestCase):
    def test_add_same_shape(self):
        a = Tensor([1, 2, 3, 4], (2, 2))
        b = Tensor([10, 20, 30, 40], (2, 2))
        self.assertEqual(to_list(a + b), [[11, 22], [33, 44]])

    def test_add_broadcast_row(self):
        a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
        b = Tensor([10, 20, 30], (3,))
        self.assertEqual(to_list(a + b), [[11, 22, 33], [14, 25, 36]])

    def test_add_does_not_modify_inputs(self):
        a = Tensor([1, 2], (1, 2))
        b = Tensor([3, 4], (1, 2))
        _ = a + b
        self.assertEqual(a.data, [1, 2])
        self.assertEqual(b.data, [3, 4])

    def test_add_other_is_view_with_offset(self):
        base = Tensor(list(range(12)), (1, 12))
        bias_k = view(base, (1, 4), (12, 1), 4)  # values 4..7
        z = Tensor([0, 0, 0, 0], (1, 4))
        self.assertEqual(to_list(z + bias_k), [[4, 5, 6, 7]])

    def test_add_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            Tensor([1, 2, 3, 4], (2, 2)) + Tensor([1, 2, 3], (3,))

    def test_mul_same_shape(self):
        a = Tensor([1, 2, 3, 4], (2, 2))
        b = Tensor([2, 3, 4, 5], (2, 2))
        self.assertEqual(to_list(a * b), [[2, 6], [12, 20]])

    def test_mul_broadcast_row(self):
        a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
        b = Tensor([1, 10, 100], (3,))
        self.assertEqual(to_list(a * b), [[1, 20, 300], [4, 50, 600]])

    def test_mul_other_is_view_with_offset(self):
        base = Tensor(list(range(12)), (1, 12))
        w = view(base, (1, 4), (12, 1), 4)  # values 4..7
        one = Tensor([1, 1, 1, 1], (1, 4))
        self.assertEqual(to_list(one * w), [[4, 5, 6, 7]])


class TestTranspose(unittest.TestCase):
    def test_shape_and_values(self):
        t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
        tt = t.transpose(0, 1)
        self.assertEqual(tt.shape, (3, 2))
        self.assertEqual(tt.stride, (1, 3))
        self.assertEqual(to_list(tt), [[1, 4], [2, 5], [3, 6]])

    def test_is_view(self):
        t = Tensor([1, 2, 3, 4], (2, 2))
        tt = t.transpose(0, 1)
        self.assertIs(tt.data, t.data)

    def test_keeps_offset(self):
        base = Tensor(list(range(8)), (2, 4))
        v = view(base, (2, 2), (4, 1), 2)
        self.assertEqual(to_list(v.transpose(0, 1)), [[2, 6], [3, 7]])


class TestReshape(unittest.TestCase):
    def test_contiguous(self):
        t = Tensor(list(range(6)), (2, 3))
        r = t.reshape((3, 2))
        self.assertEqual(r.shape, (3, 2))
        self.assertEqual(to_list(r), [[0, 1], [2, 3], [4, 5]])

    def test_non_contiguous_rearranges(self):
        t = Tensor(list(range(6)), (2, 3)).transpose(0, 1)  # [[0,3],[1,4],[2,5]]
        r = t.reshape((6,))
        self.assertEqual(to_list(r), [0, 3, 1, 4, 2, 5])

    def test_numel_mismatch_raises(self):
        with self.assertRaises(ValueError):
            Tensor(list(range(6)), (2, 3)).reshape((4, 2))


class TestMatmul(unittest.TestCase):
    def test_values(self):
        a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
        b = Tensor([7, 8, 9, 10, 11, 12], (3, 2))
        self.assertEqual(to_list(a.matmul(b)), [[58, 64], [139, 154]])

    def test_with_transposed_operand(self):
        a = Tensor([1, 2, 3, 4], (2, 2))
        b = Tensor([1, 2, 3, 4], (2, 2)).transpose(0, 1)  # [[1,3],[2,4]]
        self.assertEqual(to_list(a.matmul(b)), [[5, 11], [11, 25]])

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            Tensor([1, 2, 3, 4], (2, 2)).matmul(Tensor([1, 2, 3], (3, 1)))


class TestBuild(unittest.TestCase):
    def test_build_nested(self):
        t = Tensor(list(range(6)), (2, 3))
        self.assertEqual(t.build(t.data, t.shape), [[0, 1, 2], [3, 4, 5]])


if __name__ == "__main__":
    unittest.main()
