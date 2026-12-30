import unittest

from Value import Value


class TestValue(unittest.TestCase):
    def test_forward(self):
        a, b = Value(2), Value(3)
        self.assertEqual((a + b).data, 5)
        self.assertEqual((a * b).data, 6)

    def test_backward_simple(self):
        # y = a * b + c
        a, b, c = Value(2), Value(3), Value(4)
        y = a * b + c
        y.backward()
        self.assertEqual(a.grad, 3)
        self.assertEqual(b.grad, 2)
        self.assertEqual(c.grad, 1)

    def test_backward_reused_node(self):
        # y = a * a  ->  dy/da = 2a
        a = Value(5)
        y = a * a
        y.backward()
        self.assertEqual(a.grad, 10)

    def test_backward_diamond(self):
        # b = a + a, y = b * b  ->  y = 4a^2, dy/da = 8a
        a = Value(3)
        b = a + a
        y = b * b
        y.backward()
        self.assertEqual(a.grad, 24)

    def test_backward_twice_same_result(self):
        a, b = Value(2), Value(3)
        y = a * b
        y.backward()
        y.backward()
        self.assertEqual(a.grad, 3)


if __name__ == "__main__":
    unittest.main()
