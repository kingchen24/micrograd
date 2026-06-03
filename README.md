# micrograd - 深度学习学习优化复现版

> 基于 Andrej Karpathy 的 [micrograd](https://github.com/karpathy/micrograd) 项目 (16k+ stars, MIT License)
>
> **学习优化复现** - 添加了深度中文注释、学习笔记和扩展功能

![awww](puppy.jpg)

## 项目简介

micrograd 是一个微型的自动微分引擎（Autograd Engine），用纯 Python 实现，**零外部依赖**。

核心功能：
- **自动微分引擎** (~200 行): 实现反向传播（reverse-mode autodiff），支持动态计算图
- **神经网络库** (~60 行): 仿 PyTorch API，支持 Neuron / Layer / MLP
- **优化器扩展**: SGD、Momentum、Adam
- **损失函数**: MSE、交叉熵
- **激活函数**: ReLU、Tanh、Sigmoid、LeakyReLU、ELU、Softmax

### 为什么选这个项目学习？

| 特点 | 说明 |
|------|------|
| ⭐ **16,000+ Stars** | GitHub 高星项目，质量有保障 |
| 📝 **MIT License** | 自由使用、修改、分发 |
| 🎯 **零外部依赖** | 核心引擎只用 Python 标准库 |
| 📏 **代码极简** | 引擎 ~200 行，网络库 ~60 行 |
| 🎓 **教育性强** | 由前特斯拉 AI 总监/OpenAI 科学家 Andrej Karpathy 编写 |
| 🔬 **可运行验证** | 包含完整测试和 Jupyter 演示 |

## 快速开始

### 安装

```bash
# 零外部依赖！直接 clone 即可使用
git clone https://github.com/kingchen24/micrograd.git
cd micrograd
```

### 基础用法 - 自动微分

```python
from micrograd.engine import Value

a = Value(-4.0)
b = Value(2.0)
c = a + b          # c = -2
d = a * b + b**3   # d = 0
c += c + 1         # c = -3
c += 1 + c + (-a)  # c = 2
d += d * 2 + (b + a).relu()  # d = 0
d += 3 * d + (b - a).relu()  # d = 6
e = c - d          # e = -4
f = e**2           # f = 16
g = f / 2.0        # g = 8
g += 10.0 / f      # g = 8.625

print(f'{g.data:.4f}')  # 前向传播结果: 8.625
g.backward()             # 反向传播！
print(f'{a.grad:.4f}')  # dg/da = 138.8338
print(f'{b.grad:.4f}')  # dg/db = 645.5773
```

### 训练神经网络 - XOR 问题

```python
from micrograd.engine import Value
from micrograd.nn import MLP
from micrograd.optim import SGD, Trainer, mse_loss

# 创建模型: 2输入 → 4隐藏 → 4隐藏 → 1输出
model = MLP(2, [4, 4, 1])

# XOR 数据集
xs = [[Value(0), Value(0)], [Value(0), Value(1)],
      [Value(1), Value(0)], [Value(1), Value(1)]]
ys = [Value(0), Value(1), Value(1), Value(0)]

# 使用 Adam 优化器训练
optimizer = Adam(model.parameters(), lr=0.01)
trainer = Trainer(model, optimizer, loss_fn=mse_loss)
trainer.fit(xs, ys, epochs=500)

# 查看结果
for x in xs:
    pred = model(x)
    print(f"XOR({x[0].data}, {x[1].data}) = {pred.data:.4f}")
```

### 运行演示

```bash
# 自动微分引擎演示
python -m micrograd.engine

# 神经网络训练演示 (XOR)
python -m micrograd.nn

# 扩展功能演示 (多种优化器对比)
python -m micrograd.optim
```

### 运行测试

```bash
# 需要安装 PyTorch 作为梯度正确性参考
pip install torch
python -m pytest
```

## 项目结构

```
micrograd/
├── micrograd/              # 核心代码
│   ├── __init__.py         # 模块入口
│   ├── engine.py           # 自动微分引擎 (带深度注释)
│   ├── nn.py               # 神经网络库 (带深度注释)
│   └── optim.py            # 扩展: 优化器 + 损失函数
├── test/                   # 单元测试
├── demo.ipynb              # 二分类演示 (Moon 数据集)
├── trace_graph.ipynb       # 计算图可视化
├── NOTEBOOK.md             # 深度学习笔记
├── LICENSE                 # MIT License
└── README.md               # 本文件
```

## 学习笔记

详细的学习笔记请参阅 [NOTEBOOK.md](NOTEBOOK.md)，涵盖：
- 自动微分的数学原理
- 计算图与拓扑排序
- 链式法则与反向传播算法
- 各种激活函数的梯度推导
- 神经网络训练完整流程

## 扩展优化

在原版基础上添加了以下扩展：

| 模块 | 功能 |
|------|------|
| **激活函数** | Softmax, LeakyReLU, ELU |
| **损失函数** | MSE, 交叉熵, 二分类交叉熵 |
| **优化器** | SGD, Momentum, Adam |
| **工具** | Trainer 训练封装 |

## 许可证

MIT License - 原始项目版权归 Andrej Karpathy 所有。

本仓库为学习优化复现版本，添加了中文注释、学习笔记和扩展功能。
