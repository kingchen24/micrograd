# micrograd 深度学习笔记

> 基于 Andrej Karpathy 的 [micrograd](https://github.com/karpathy/micrograd) 项目 (16k+ stars, MIT License)
> 从零理解自动微分、反向传播和神经网络

---

## 目录

1. [什么是自动微分 (Autograd)？](#1-什么是自动微分-autograd)
2. [计算图 (Computation Graph)](#2-计算图-computation-graph)
3. [链式法则与反向传播](#3-链式法则与反向传播)
4. [micrograd 核心实现解析](#4-micrograd-核心实现解析)
5. [神经网络构建](#5-神经网络构建)
6. [完整训练流程](#6-完整训练流程)
7. [关键概念速查表](#7-关键概念速查表)

---

## 1. 什么是自动微分 (Autograd)？

### 手动求导 vs 数值微分 vs 符号微分 vs 自动微分

| 方法 | 原理 | 优点 | 缺点 |
|------|------|------|------|
| **手动求导** | 手算公式 | 精确 | 复杂函数不可行 |
| **数值微分** | f'(x) ≈ (f(x+h)-f(x))/h | 简单 | 不精确，慢 |
| **符号微分** | 规则推导表达式 | 精确表达式 | 表达式膨胀 |
| **自动微分** | 链式法则分解计算 | 精确且高效 | 需要构建计算图 |

### 为什么深度学习需要自动微分？

现代神经网络有百万/亿级参数，每个参数都需要梯度来更新。手动求导完全不可能。
自动微分让你只需要定义**前向传播**，梯度自动计算。

```python
# 不需要手动计算梯度：
# 你写: loss = model(x)
# 系统自动: loss.backward() → 所有参数的 .grad 自动填充
```

---

## 2. 计算图 (Computation Graph)

计算图是一个**有向无环图 (DAG)**，其中:
- **节点** = 变量/值
- **边** = 操作（运算）

### 示例: y = (a + b) * c

```
    a(2)    b(3)
      \     /
       \   /
        (+)  → d(5)    c(4)
          \            /
           \          /
            \        /
             \      /
              (*) → y(20)
```

**前向传播**: 从叶子到根，计算每个节点的值
- d = a + b = 5
- y = d * c = 20

**反向传播**: 从根到叶子，计算每个节点的梯度
- ∂y/∂y = 1
- ∂y/∂d = c = 4, ∂y/∂c = d = 5
- ∂y/∂a = ∂y/∂d * ∂d/∂a = 4 * 1 = 4
- ∂y/∂b = ∂y/∂d * ∂d/∂b = 4 * 1 = 4

---

## 3. 链式法则与反向传播

### 链式法则 (Chain Rule)

如果 z = g(y) 且 y = f(x)，则:
```
∂z/∂x = ∂z/∂y * ∂y/∂x
```

多层嵌套:
```
∂L/∂x = ∂L/∂y_n * ∂y_n/∂y_{n-1} * ... * ∂y_1/∂x
```

### 反向传播算法

```
1. 前向传播: 计算所有节点的值
2. 初始化: 设置输出节点梯度 = 1
3. 逆拓扑序遍历:
   对每个节点，计算其局部梯度 × 上游梯度
   传递给前驱节点
```

### 为什么叫"反向"传播？

因为梯度从输出向输入方向流动，与计算方向相反。

---

## 4. micrograd 核心实现解析

### engine.py - 自动微分引擎 (~200 行)

#### Value 类

```python
class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data       # 标量值
        self.grad = 0.0        # 梯度 (初始为0)
        self._prev = set(_children)  # 前驱节点
        self._op = _op         # 操作名
        self._backward = lambda: None  # 局部梯度函数
```

#### 关键操作的梯度

| 操作 | 前向 | 局部梯度 (∂out/∂self) | 代码 |
|------|------|----------------------|------|
| `a + b` | a + b | 1 | `self.grad += out.grad` |
| `a * b` | a * b | b | `self.grad += other.data * out.grad` |
| `x^n` | x^n | n·x^(n-1) | `self.grad += n * x^(n-1) * out.grad` |
| `ReLU(x)` | max(0,x) | 1 if x>0 else 0 | `self.grad += (out.data>0) * out.grad` |
| `tanh(x)` | tanh(x) | 1-tanh²(x) | `self.grad += (1-t²) * out.grad` |

#### 反向传播核心

```python
def backward(self):
    # 1. 拓扑排序 (DFS后序遍历)
    topo = []
    visited = set()
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo.append(v)
    build_topo(self)

    # 2. 设置输出梯度为1
    self.grad = 1.0

    # 3. 逆序传播
    for v in reversed(topo):
        v._backward()
```

### nn.py - 神经网络库 (~60 行)

```
Module (基类)
├── Neuron (神经元: w·x + b → activation)
├── Layer  (全连接层: nout 个 Neuron)
└── MLP    (多层感知机: 多层 Layer 堆叠)
```

#### 设计模式: 仿 PyTorch API

| micrograd | PyTorch |
|-----------|---------|
| `Module` | `nn.Module` |
| `Neuron(nin)` | `nn.Linear(nin, 1)` |
| `Layer(nin, nout)` | `nn.Linear(nin, nout)` |
| `MLP(nin, nouts)` | `nn.Sequential(...)` |
| `model.zero_grad()` | `optimizer.zero_grad()` |
| `model.parameters()` | `model.parameters()` |

---

## 5. 神经网络构建

### XOR 问题示例

XOR 是经典的非线性可分问题，单层网络无法解决：

| x1 | x2 | XOR |
|----|----|-----|
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

需要至少一个隐藏层 + 非线性激活函数。

```python
# 创建模型: 2输入 → 4隐藏 → 4隐藏 → 1输出
model = MLP(2, [4, 4, 1])

# 训练
for epoch in range(epochs):
    ypred = [model(x) for x in xs]
    loss = sum((yp - yt)**2 for yp, yt in zip(ypred, ys))
    
    model.zero_grad()
    loss.backward()
    
    for p in model.parameters():
        p.data -= lr * p.grad
```

---

## 6. 完整训练流程

```
┌─────────────────────────────────────────────────────┐
│                    训练循环                          │
│                                                     │
│  for epoch in range(num_epochs):                    │
│    ┌─────────────────────────────────────────┐      │
│    │ 1. 前向传播: y_pred = model(x)          │      │
│    │    (数据从输入流向输出)                  │      │
│    ├─────────────────────────────────────────┤      │
│    │ 2. 计算损失: loss = criterion(yp, yt)   │      │
│    ├─────────────────────────────────────────┤      │
│    │ 3. 清零梯度: model.zero_grad()          │      │
│    │    (否则梯度会累加！)                    │      │
│    ├─────────────────────────────────────────┤      │
│    │ 4. 反向传播: loss.backward()            │      │
│    │    (梯度从输出流向输入)                  │      │
│    ├─────────────────────────────────────────┤      │
│    │ 5. 更新参数: p -= lr * p.grad           │      │
│    │    (沿负梯度方向移动 = 梯度下降)         │      │
│    └─────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────┘
```

### 为什么需要 zero_grad()？

PyTorch/micrograd 中梯度默认是**累加**的。如果不清零，梯度会包含之前步骤的值。

```python
# 错误示范 (梯度会越来越大)
loss.backward()
loss.backward()  # grad = 2× 正确值！

# 正确做法
model.zero_grad()
loss.backward()
```

---

## 7. 关键概念速查表

| 概念 | 定义 | 比喻 |
|------|------|------|
| **梯度** | 函数在某点变化最快的方向 | 山的最陡坡方向 |
| **反向传播** | 用链式法则计算所有参数的梯度 | 从山顶往山脚传话 |
| **学习率** | 每次参数更新的步长 | 下山的步幅 |
| **梯度下降** | 沿负梯度方向更新参数 | 沿最陡方向下山 |
| **激活函数** | 引入非线性 | 弯曲的透镜 |
| **过拟合** | 训练好但测试差 | 背答案而非理解 |
| **损失函数** | 衡量预测与真实的差距 | 离目标的距离 |

### 常见激活函数对比

| 函数 | 公式 | 范围 | 梯度特点 |
|------|------|------|----------|
| Sigmoid | 1/(1+e⁻ˣ) | (0,1) | 两端趋近0，易饱和 |
| Tanh | (eˣ-e⁻ˣ)/(eˣ+e⁻ˣ) | (-1,1) | 两端趋近0，零中心 |
| ReLU | max(0,x) | [0,∞) | x>0时恒为1，不会饱和 |

---

## 学习路径建议

1. **先看代码**: 运行 `python engine.py` 和 `python nn.py` 查看演示
2. **理解引擎**: 仔细阅读 engine.py 的注释，理解每个操作的梯度计算
3. **手动推导**: 画一个简单计算图，手动计算前向和反向
4. **调试观察**: 打印每个节点的 data 和 grad
5. **扩展实验**: 尝试添加新的操作（如 softmax, cross-entropy loss）

---

## 参考资源

- [micrograd 原项目](https://github.com/karpathy/micrograd)
- [Karpathy: The spelled-out intro to neural networks and backpropagation (YouTube)](https://www.youtube.com/watch?v=VMj-3S1tkuY)
- [Karpathy: micrograd 博客](https://karpathy.medium.com/)
