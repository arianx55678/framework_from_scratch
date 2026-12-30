def compute_stride(shape: tuple) -> tuple:
    if len(shape) == 0:
        return ()
    result: tuple = (1,)
    shape = shape[::-1]
    for index in range(len(shape) - 1):
        result = (shape[index] * result[0],) + result

    return result


def numel(shape: tuple):
    """
    這個shape 總共有幾個元素
    """
    result = 1
    for i in shape:
        result *= i
    return result


def all_indices(shape: tuple):
    """ 回傳給訂shape 的tensor 的所有座標 ex: (0,0,0), (0,0,1)... """
    if len(shape) == 0:
        return [()]
    result = []
    for i in range(shape[0]):
        for rest in all_indices(shape[1:]):
            result.append((i,) + rest)

    return result


class Tensor:
    def __init__(self, data: list, shape: tuple):
        if numel(shape) != len(data):
            raise ValueError(f"shape: {numel(shape)} 和 資料總數: {len(data)}對應不上")

        # data 是攤平後的一維 list
        self.data: list = data
        self.shape: tuple = shape
        self.stride: tuple = compute_stride(shape)
        self.offset = 0

    def __getitem__(self, idx: tuple):
        # idx 例如 (1, 2)，回傳對應的那個數字
        flat_idx = 0
        for i in range(len(idx)):
            flat_idx += idx[i] * self.stride[i]
        return self.data[flat_idx + self.offset]

    def __setitem__(self, idx: tuple, value):
        # idx 例如 (1, 2)，將該座標的data轉成某個數值
        flat_idx = 0
        for i in range(len(idx)):
            flat_idx += idx[i] * self.stride[i]
        self.data[flat_idx + self.offset] = value

    def __add__(self, other):
        min_dims = min(len(self.shape), len(other.shape))

        for i in range(min_dims):
            if self.shape[-1 - i] != other.shape[-1 - i] and (self.shape[-1 - i] != 1 or other.shape[-1 - i] != 1):
                raise ValueError()

        # [ [a,b,c], [a,b,c] ] 加上 [d, e, f]， 兩個shape 不一樣，但我可以透過把 [d, e, f] 乘以 2，以滿足兩邊的shape相同
        # 但我不想真的複製資料，太貴。所以我原本預計新增的[d, e, f]列，可以透過特殊的stride，讓程式讀原本有的[d, e, f]，達到不用在複製一次的效果
        # 建立特殊的stride: virtual_stride
        virtual_stride: tuple = other.stride
        for i in range(len(self.shape) - len(other.shape)):
            virtual_stride = (0,) + virtual_stride

        assert len(virtual_stride) == len(self.shape)

        out = Tensor([0] * numel(self.shape), self.shape)
        tmp = Tensor(self.data, self.shape)
        tmp.data = other.data
        tmp.stride = virtual_stride
        tmp.offset = other.offset

        for coord in all_indices(self.shape):
            out[coord] = self[coord] + tmp[coord]
        return out

    def __mul__(self, other):
        for i in range(min(len(self.shape), len(other.shape))):

            if self.shape[-1 - i] != other.shape[-1 - i]:
                raise ValueError()

        # [ [a,b,c], [a,b,c] ] 加上 [d, e, f]， 兩個shape 不一樣，但我可以透過把 [d, e, f] 乘以 2，以滿足兩邊的shape相同
        # 但我不想真的複製資料，太貴。所以我原本預計新增的[d, e, f]列，可以透過特殊的stride，讓程式讀原本有的[d, e, f]，達到不用在複製一次的效果
        # 建立特殊的stride: virtual_stride
        virtual_stride: tuple = other.stride
        for i in range(len(self.shape) - len(other.shape)):
            virtual_stride = (0,) + virtual_stride

        assert len(virtual_stride) == len(self.shape)

        out = Tensor([0] * numel(self.shape), self.shape)
        tmp = Tensor(self.data, self.shape)
        tmp.data = other.data
        tmp.stride = virtual_stride
        tmp.offset = other.offset

        for coord in all_indices(self.shape):
            out[coord] = self[coord] * tmp[coord]
        return out

    def build(self, data: list, shape: tuple):
        result = []
        if len(shape) == 0:
            return data[0]

        nums = 1
        for i in range(1, len(shape)):
            nums *= shape[i]

        for i in range(shape[0]):
            result.append(self.build(data[i * nums: (i + 1) * nums], shape[1:]))

        return result

    def transpose(self, dim0, dim1):
        new_shape = list(self.shape)
        tmp = new_shape[dim0]
        new_shape[dim0] = new_shape[dim1]
        new_shape[dim1] = tmp

        # 不要直接assign data，因為self.data數目可能和 new_shape不一樣
        out = Tensor([0] * numel(tuple(new_shape)), tuple(new_shape))
        out.data = self.data

        out.stride = self.stride
        new_stride = list(self.stride)
        new_stride[dim1], new_stride[dim0] = self.stride[dim0], new_stride[dim1]
        out.stride = tuple(new_stride)
        out.offset = self.offset
        return out

    def reshape(self, new_shape):
        """
            資料在記憶體的擺放順序不一定符合shape的樣子
            reshape把data在記憶體中的擺放順序，變成符合shape的擺放順序
        """

        if numel(new_shape) != numel(self.shape):
            raise ValueError()

        if self.is_contiguous():
            return Tensor(self.data, tuple(new_shape))

        re_arranged_data = []
        for coord in all_indices(self.shape):
            re_arranged_data.append(self[coord])

        out = Tensor(self.data, tuple(new_shape))
        out.data = re_arranged_data
        return out

    def is_contiguous(self):
        return self.stride == compute_stride(self.shape)

    def matmul(self, other):
        """ 做矩陣乘法 """

        # self: shape (m, k)，other: shape (k, n)
        # 回傳新的 Tensor，shape (m, n)
        # k 對不上要 raise ValueError
        if self.shape[1] != other.shape[0]:
            raise ValueError(
                "shape 對應不上，無法運算"
                f"{self.shape} @ {other.shape}"
                )

        new_shape = (self.shape[0], other.shape[1])
        out: Tensor = Tensor(
            [0] * numel(new_shape),
            new_shape
        )

        for i in range(self.shape[0]):
            for j in range(other.shape[1]):
                for k in range(self.shape[1]):
                    tmp = out[i, j]
                    tmp += self[i, k] * other[k, j]
                    out[i, j] = tmp

        return out
