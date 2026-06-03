"""
micrograd 神经网络库 - 深度注释学习版
=====================================
在 engine.py 的自动微分引擎之上，构建了一个类似 PyTorch 的神经网络库。
只有约 60 行代码，实现了:
- Module 基类 (类似 torch.nn.Module)
- Neuron (神经元)
- Layer (全连接层)
- MLP (多层感知机)

设计理念:
- 仿 PyTorch API，让学习者能平滑过渡到 PyTorch
- 每个组件都支持自动微分 (因为参数都是 Value 对象)
- Module.zero_grad() 清零梯度，Module.parameters() 收集所有参数
"""

import random
from micrograd.engine import Value


class Module:
    """
    神经网络模块基类。

    类似于 PyTorch 的 torch.nn.Module，提供:
    - zero_grad(): 将所有参数的梯度清零
    - parameters(): 返回所有可训练参数的列表

    在训练循环中:
    1. model.zero_grad()  # 清零上一步的梯度
    2. output = model(input)  # 前向传播
    3. loss.backward()  # 反向传播
    4. 更新参数: for p in model.parameters(): p.data -= lr * p.grad
    """

    def zero_grad(self):
        """将所有参数的梯度重置为 0。每次反向传播前必须调用！"""
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        """返回所有可训练参数 (Value 对象) 的列表。子类需要重写此方法。"""
        return []


class Neuron(Module):
    """
    单个神经元: y = activation(w·x + b)

    数学表示:
    - 线性部分: z = Σ(w_i * x_i) + b  (加权和 + 偏置)
    - 非线性部分: a = activation(z)    (激活函数)

    参数:
        nin: 输入维度 (权重数量)
        nonlin: 是否使用非线性激活 (True=ReLU, False=线性)
    """

    def __init__(self, nin, nonlin=True):
        # 权重初始化: 在 [-1, 1] 之间均匀随机
        # 这种小范围随机初始化有助于稳定训练
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)  # 偏置初始化为 0
        self.nonlin = nonlin

    def __call__(self, x):
        """
        前向传播: 计算加权和，然后应用激活函数。

        act = Σ(w_i * x_i) + b
        然后如果 nonlin=True: act = ReLU(act)
        """
        # sum() 的第二个参数是初始值
        # zip 将权重和输入配对，逐一相乘后求和
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.relu() if self.nonlin else act

    def parameters(self):
        """返回所有权重和偏置"""
        return self.w + [self.b]

    def __repr__(self):
        return f"{'ReLU' if self.nonlin else 'Linear'}Neuron({len(self.w)})"


class Layer(Module):
    """
    全连接层: 包含 nout 个 Neuron，每个接收 nin 维输入。

    相当于 PyTorch 的 torch.nn.Linear(nin, nout)

    参数:
        nin: 输入维度
        nout: 输出维度 (神经元数量)
    """

    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        """
        前向传播: 每个神经元独立计算，返回输出列表。
        如果只有一个神经元，直接返回该值（而不是列表）。
        """
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        """收集所有神经元的参数"""
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    """
    多层感知机 (Multi-Layer Perceptron)

    结构: 输入层 → 隐藏层1 → 隐藏层2 → ... → 输出层

    参数:
        nin: 输入维度
        nouts: 各层输出维度的列表，例如 [16, 16, 1] 表示:
               输入 → 16 个隐藏神经元 → 16 个隐藏神经元 → 1 个输出神经元

    注意:
    - 所有隐藏层使用 ReLU 激活函数
    - 最后一层不使用激活函数 (nonlin=False)，便于回归任务
    """

    def __init__(self, nin, nouts):
        # 构建包含输入维度的完整尺寸列表
        sz = [nin] + nouts
        # 逐层创建，最后一层不使用激活函数
        self.layers = [
            Layer(sz[i], sz[i + 1], nonlin=i != len(nouts) - 1)
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        """
        前向传播: 数据依次流过每一层

        例如: x → Layer1 → ReLU → Layer2 → ReLU → Layer3 → output
        """
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        """收集所有层的所有参数"""
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"


# ============================================================
# 使用示例：训练一个二分类器
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("micrograd 神经网络 - 二分类演示")
    print("=" * 60)

    # 创建模型: 2 输入 → 4 隐藏 → 4 隐藏 → 1 输出
    model = MLP(2, [4, 4, 1])
    print(f"\n模型结构: {model}")
    print(f"参数数量: {len(model.parameters())}")

    # 简单的 XOR 数据集 (经典的非线性可分问题)
    # XOR: 相同输出 0，不同输出 1
    xs = [
        [Value(0.0), Value(0.0)],
        [Value(0.0), Value(1.0)],
        [Value(1.0), Value(0.0)],
        [Value(1.0), Value(1.0)],
    ]
    ys = [Value(0.0), Value(1.0), Value(1.0), Value(0.0)]

    # 训练循环
    learning_rate = 0.1
    epochs = 200

    print(f"\n训练 XOR 问题 ({epochs} 轮)...")
    for epoch in range(epochs):
        # 前向传播: 计算每个样本的预测
        ypred = [model(x) for x in xs]

        # 计算均方误差损失: loss = Σ(y_pred - y_true)^2 / N
        loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))
        loss = loss * (1.0 / len(xs))  # 除以样本数

        # 反向传播
        model.zero_grad()
        loss.backward()

        # 梯度下降更新参数
        for p in model.parameters():
            p.data -= learning_rate * p.grad

        if epoch % 40 == 0:
            predictions = [yp.data for yp in ypred]
            print(f"  Epoch {epoch:3d}: loss={loss.data:.6f}, preds={[f'{p:.3f}' for p in predictions]}")

    # 最终结果
    print(f"\n最终预测:")
    for i, (x, ypred) in enumerate(zip(xs, ypred)):
        x_vals = [v.data for v in x]
        print(f"  XOR{x_vals} = {ypred.data:.4f} (目标: {ys[i].data})")

    print("\n" + "=" * 60)
    print("演示完成！神经网络核心仅 ~60 行，零外部依赖。")
    print("=" * 60)
