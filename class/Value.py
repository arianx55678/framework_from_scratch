class Value:
    def __init__(self, data, _prev=(), _op=""):
        self.data = data  # 這個數字的值
        self.grad = 0  # 梯度，backward 之後才會填
        self._prev = _prev  # 由哪些 Value 算出來的（輸入是誰）
        self._op = _op  # 用了什麼運算

    def __add__(self, other):
        # 回傳一個新的 Value，記住輸入和運算
        result = Value(self.data + other.data, (self, other), "+")
        return result

    def __mul__(self, other):
        result = Value(self.data * other.data, (self, other), "*")
        return result

    def _backward_step(self):
        # 根據 self._op，把 self.grad 傳給 self._prev 裡的兩個來源
        # 葉節點（_prev 是空的）什麼都不用做
        if self._prev == ():
            return self.grad
        else:
            a, b = self._prev[0], self._prev[1]

            if self._op == "+":
                a.grad += self.grad
                b.grad += self.grad
            elif self._op == "*":
                a.grad += b.data * self.grad
                b.grad += a.data * self.grad

        return self.grad

    def backward(self):
        # 階段 1：只走圖、排順序，完全不碰 grad
        order = []
        handled = set()
        self._build_order(order, handled)

        # 階段 2：照倒過來的順序，每個節點傳一次
        for node in order:
            node.grad = 0
        self.grad = 1
        for node in reversed(order):
            node._backward_step()

    def _build_order(self, order: list, handled: set):
        if self in handled:
            return
        else:
            handled.add(self)

        if self._prev == ():
            order.append(self)
            return


        self._prev[0]._build_order(order, handled)
        self._prev[1]._build_order(order, handled)

        order.append(self)