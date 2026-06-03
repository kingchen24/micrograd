"""
micrograd - A tiny scalar-valued autograd engine
=================================================
基于 Andrej Karpathy 的 micrograd 项目 (MIT License, 16k+ stars)
学习优化复现版，添加了深度注释和扩展功能。

原始项目: https://github.com/karpathy/micrograd

用法:
    from micrograd.engine import Value
    from micrograd.nn import MLP

    model = MLP(2, [4, 4, 1])
    # ... 训练模型
"""

from micrograd.engine import Value
from micrograd.nn import Module, Neuron, Layer, MLP
from micrograd.optim import SGD, Momentum, Adam, Trainer, mse_loss, binary_cross_entropy

__all__ = [
    'Value',
    'Module', 'Neuron', 'Layer', 'MLP',
    'SGD', 'Momentum', 'Adam', 'Trainer',
    'mse_loss', 'binary_cross_entropy',
]
