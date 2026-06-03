"""
micrograd 自动微分引擎 - 深度注释学习版
==========================================
这是 Andrej Karpathy 的 micrograd 项目的学习注释版本。
原始项目: https://github.com/karpathy/micrograd (MIT License, 16k+ stars)

核心概念:
- 自动微分 (Autograd): 自动计算任意复杂函数的导数/梯度
- 反向传播 (Backpropagation): 通过链式法则从输出向输入计算梯度
- 计算图 (Computation Graph): 用 DAG (有向无环图) 表示计算过程

这个引擎只处理标量 (scalar) 值，用纯 Python 实现，零外部依赖。
整个反向传播的核心就是高中微积分中的链式法则。
"""

import math


class Value:
    """
    标量值节点，同时也是计算图中的一个节点。

    每个 Value 对象存储:
    - data: 实际的数值
    - grad: 该节点相对于最终输出的梯度 (偏导数)
    - _prev: 前驱节点集合 (用于构建计算图)
    - _op: 产生该节点的操作名称 (用于可视化和调试)
    - _backward: 反向传播函数 (局部梯度计算)
    """

    def __init__(self, data, _children=(), _op=''):
        """
        初始化一个 Value 节点。

        参数:
            data: 标量数值 (int 或 float)
            _children: 产生此节点的父节点元组
            _op: 操作名称字符串 (如 '+', '*', 'ReLU', 'tanh')
        """
        self.data = data
        self.grad = 0.0  # 梯度初始化为 0
        # 反向传播时需要调用的局部梯度函数
        # 默认为空操作，叶子节点 (输入/参数) 不需要反向传播
        self._backward = lambda: None
        self._prev = set(_children)  # 前驱节点集合
        self._op = _op  # 操作名称

    # ============================================================
    # 基本运算操作 (每个操作都同时定义前向和反向传播)
    # ============================================================

    def __add__(self, other):
        """
        加法: self + other

        前向: out = a + b
        反向: ∂out/∂a = 1, ∂out/∂b = 1
        所以: a.grad += 1 * out.grad, b.grad += 1 * out.grad

        链式法则: ∂L/∂a = ∂L/∂out * ∂out/∂a = out.grad * 1
        """
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += out.grad  # ∂out/∂self = 1
            other.grad += out.grad  # ∂out/∂other = 1
        out._backward = _backward

        return out

    def __mul__(self, other):
        """
        乘法: self * other

        前向: out = a * b
        反向: ∂out/∂a = b, ∂out/∂b = a
        所以: a.grad += b.data * out.grad, b.grad += a.data * out.grad

        链式法则: ∂L/∂a = ∂L/∂out * ∂out/∂a = out.grad * b
        """
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad  # ∂out/∂self = other
            other.grad += self.data * out.grad  # ∂out/∂other = self
        out._backward = _backward

        return out

    def __pow__(self, other):
        """
        幂运算: self ** other

        前向: out = x^n
        反向: ∂out/∂x = n * x^(n-1)

        链式法则: ∂L/∂x = ∂L/∂out * ∂out/∂x = out.grad * n * x^(n-1)
        """
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        """
        ReLU 激活函数: max(0, x)

        前向: out = x if x > 0 else 0
        反向: ∂out/∂x = 1 if x > 0 else 0

        如果输入 > 0，梯度原样通过；否则梯度为 0（梯度消失）
        这就是 ReLU 的稀疏激活特性：负半区梯度为零
        """
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def tanh(self):
        """
        Tanh 激活函数: tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))

        前向: out = tanh(x)
        反向: ∂tanh(x)/∂x = 1 - tanh(x)^2 = 1 - out^2

        Tanh 输出范围 (-1, 1)，以 0 为中心，梯度比 sigmoid 更大
        """
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')

        def _backward():
            self.grad += (1 - t ** 2) * out.grad  # tanh 的导数: 1 - tanh(x)^2
        out._backward = _backward

        return out

    def sigmoid(self):
        """
        Sigmoid 激活函数: sigmoid(x) = 1 / (1 + e^(-x))

        前向: out = sigmoid(x)
        反向: ∂sigmoid(x)/∂x = sigmoid(x) * (1 - sigmoid(x)) = out * (1 - out)

        Sigmoid 输出范围 (0, 1)，适合二分类输出层
        但容易梯度饱和：|x| 大时梯度接近 0
        """
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), 'sigmoid')

        def _backward():
            self.grad += (s * (1 - s)) * out.grad
        out._backward = _backward

        return out

    def exp(self):
        """
        指数函数: e^x

        前向: out = e^x
        反向: ∂e^x/∂x = e^x = out

        指数函数的特点是导数等于自身
        """
        e = math.exp(self.data)
        out = Value(e, (self,), 'exp')

        def _backward():
            self.grad += e * out.grad
        out._backward = _backward

        return out

    def log(self):
        """
        自然对数: ln(x)

        前向: out = ln(x)
        反向: ∂ln(x)/∂x = 1/x

        常用于对数似然损失函数
        """
        out = Value(math.log(self.data), (self,), 'log')

        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward

        return out

    # ============================================================
    # 反向传播 - 整个引擎的核心！
    # ============================================================

    def backward(self):
        """
        执行反向传播，计算整个计算图中所有节点的梯度。

        算法步骤:
        1. 拓扑排序: 从当前节点出发，按依赖关系排序所有节点
           (前驱节点必须先计算，所以放在列表前面)
        2. 初始化: 设置自己的梯度为 1 (∂L/∂L = 1)
        3. 反向遍历: 按拓扑序的逆序，依次调用每个节点的 _backward()
           将梯度从输出传播到输入

        这本质上是链式法则的自动化实现:
        ∂L/∂x = Σ_{y 是 x 的后继} ∂L/∂y * ∂y/∂x

        其中 _backward() 计算的就是 ∂y/∂x 部分
        """
        # 步骤 1: 拓扑排序 (DFS 后序遍历)
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # 步骤 2: 初始化输出梯度为 1
        # (损失函数对自己求导 = 1)
        self.grad = 1.0

        # 步骤 3: 逆拓扑序反向传播梯度
        for v in reversed(topo):
            v._backward()

    # ============================================================
    # 运算符重载 (Python 语法糖)
    # ============================================================

    def __neg__(self):  # -self
        return self * -1

    def __radd__(self, other):  # other + self (右加法)
        return self + other

    def __sub__(self, other):  # self - other
        return self + (-other)

    def __rsub__(self, other):  # other - self
        return other + (-self)

    def __rmul__(self, other):  # other * self (右乘法)
        return self * other

    def __truediv__(self, other):  # self / other = self * other^(-1)
        return self * other ** -1

    def __rtruediv__(self, other):  # other / self
        return other * self ** -1

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


# ============================================================
# 使用示例：演示自动微分的魔力
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("micrograd 自动微分引擎 - 演示")
    print("=" * 60)

    # 示例 1: 简单表达式的梯度
    print("\n[示例 1] 简单表达式: y = a*b + c, 其中 a=2, b=3, c=10")
    a = Value(2.0)
    b = Value(3.0)
    c = Value(10.0)
    y = a * b + c  # y = 2*3 + 10 = 16
    y.backward()

    print(f"  y = {y.data}")  # 16
    print(f"  ∂y/∂a = {a.grad} (应为 3)")  # ∂y/∂a = b = 3
    print(f"  ∂y/∂b = {b.grad} (应为 2)")  # ∂y/∂b = a = 2
    print(f"  ∂y/∂c = {c.grad} (应为 1)")  # ∂y/∂c = 1

    # 示例 2: 复合函数
    print("\n[示例 2] 复合函数: y = (a + b) * c, 其中 a=2, b=3, c=4")
    a = Value(2.0)
    b = Value(3.0)
    c = Value(4.0)
    d = a + b   # d = 5
    y = d * c   # y = 20
    y.backward()

    print(f"  y = {y.data}")  # 20
    print(f"  ∂y/∂a = {a.grad} (应为 4)")  # ∂y/∂a = c = 4
    print(f"  ∂y/∂b = {b.grad} (应为 4)")  # ∂y/∂b = c = 4
    print(f"  ∂y/∂c = {c.grad} (应为 5)")  # ∂y/∂c = d = 5

    # 示例 3: 神经网络风格的计算
    print("\n[示例 3] 神经元计算: y = ReLU(w1*x1 + w2*x2 + b)")
    x1 = Value(2.0)
    x2 = Value(0.0)
    w1 = Value(-3.0)
    w2 = Value(1.0)
    b = Value(6.88)

    z = w1 * x1 + w2 * x2 + b  # = -6 + 0 + 6.88 = 0.88
    y = z.relu()               # ReLU(0.88) = 0.88

    y.backward()

    print(f"  z = {z.data:.4f}, y = {y.data:.4f}")
    print(f"  ∂y/∂w1 = {w1.grad:.4f} (应为 2.0)")
    print(f"  ∂y/∂w2 = {w2.grad:.4f} (应为 0.0)")
    print(f"  ∂y/∂b  = {b.grad:.4f}  (应为 1.0)")

    print("\n" + "=" * 60)
    print("演示完成！核心引擎仅 ~200 行，零外部依赖。")
    print("=" * 60)
