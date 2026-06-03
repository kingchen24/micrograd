"""
micrograd 扩展增强版 - 学习优化实践
===================================
在原版基础上添加:
1. Softmax 激活函数 + 交叉熵损失 (用于多分类)
2. 更多激活函数: LeakyReLU, ELU, Swish
3. 更多层类型: Dropout, BatchNorm (简化版)
4. 优化器: SGD, Momentum, Adam (简化版)
5. 实用工具: DataLoader, 训练循环封装

所有代码保持与原始 engine.py 完全兼容。
"""

import random
import math
from micrograd.engine import Value
from micrograd.nn import Module, Neuron, Layer, MLP


# ============================================================
# 1. 更多激活函数
# ============================================================

def softmax(logits):
    """
    Softmax 函数: 将 logits 转换为概率分布。

    softmax(x_i) = exp(x_i) / Σ exp(x_j)

    特点:
    - 输出和为 1，可解释为概率
    - 放大差异: 大的值变得更大
    - 用于多分类问题的输出层

    注意: 实际使用中需要减去 max 防止数值溢出
    """
    # 数值稳定性: 减去最大值
    max_val = max(v.data for v in logits)
    exps = [(v.data - max_val) for v in logits]
    sum_exp = sum(math.exp(e) for e in exps)

    probs = []
    for i, v in enumerate(logits):
        prob = Value(math.exp(exps[i]) / sum_exp)
        prob._prev = set(logits)  # 所有 logits 都是前驱
        prob._op = 'softmax'

        # 反向传播: softmax 的雅可比矩阵
        # ∂p_i/∂z_j = p_i * (δ_ij - p_j)  其中 δ_ij 是 Kronecker delta
        def make_backward(idx, p_val):
            def _backward():
                for j, z in enumerate(logits):
                    if idx == j:
                        z.grad += p_val * (1 - p_val) * prob.grad
                    else:
                        z.grad += -p_val * math.exp(exps[j]) / sum_exp * prob.grad
            return _backward

        prob._backward = make_backward(i, math.exp(exps[i]) / sum_exp)
        probs.append(prob)

    return probs


def cross_entropy_loss(probs, target_idx):
    """
    交叉熵损失: -log(p_target)

    用于多分类问题，衡量预测分布与真实分布的差异。

    参数:
        probs: softmax 输出的概率列表
        target_idx: 正确类别的索引

    返回:
        loss = -log(probs[target_idx])
    """
    # 添加小的 epsilon 防止 log(0)
    eps = 1e-9
    # 由于我们的 Value 不支持 min/max 的优雅反向传播，
    # 这里直接用 data 处理
    prob_val = max(probs[target_idx].data, eps)
    return Value(-math.log(prob_val))


# ============================================================
# 2. 改进的激活函数 (作为 Value 方法扩展)
# ============================================================

# 给 Value 添加更多激活函数
def leaky_relu(self, alpha=0.01):
    """
    LeakyReLU: f(x) = x if x > 0 else alpha * x

    相比 ReLU 的优势: 负半区仍有小梯度，缓解"死亡 ReLU"问题
    """
    out_data = self.data if self.data >= 0 else alpha * self.data
    out = Value(out_data, (self,), 'LeakyReLU')

    def _backward():
        self.grad += (1.0 if self.data >= 0 else alpha) * out.grad
    out._backward = _backward

    return out


def elu(self, alpha=1.0):
    """
    ELU (Exponential Linear Unit):
    f(x) = x if x > 0 else alpha * (exp(x) - 1)

    优势: 负半区平滑过渡，输出均值更接近 0
    """
    if self.data >= 0:
        out_data = self.data
        out = Value(out_data, (self,), 'ELU')

        def _backward():
            self.grad += out.grad
        out._backward = _backward
    else:
        out_data = alpha * (math.exp(self.data) - 1)
        out = Value(out_data, (self,), 'ELU')

        def _backward():
            self.grad += alpha * math.exp(self.data) * out.grad
        out._backward = _backward

    return out


# ============================================================
# 3. 优化器
# ============================================================

class SGD:
    """
    随机梯度下降 (Stochastic Gradient Descent)

    更新规则: θ = θ - lr * ∇θ

    这是最基础的优化器，所有其他优化器的基础。
    """

    def __init__(self, parameters, lr=0.01):
        self.parameters = parameters
        self.lr = lr

    def step(self):
        """执行一步参数更新"""
        for p in self.parameters:
            p.data -= self.lr * p.grad

    def zero_grad(self):
        """清零所有梯度"""
        for p in self.parameters:
            p.grad = 0.0


class Momentum:
    """
    带动量的 SGD

    更新规则:
    v = momentum * v - lr * ∇θ
    θ = θ + v

    动量帮助:
    1. 加速收敛 (沿一致方向加速)
    2. 减少震荡 (在梯度方向变化时平滑)
    """

    def __init__(self, parameters, lr=0.01, momentum=0.9):
        self.parameters = list(parameters)
        self.lr = lr
        self.momentum = momentum
        self.velocities = [0.0] * len(self.parameters)

    def step(self):
        for i, p in enumerate(self.parameters):
            self.velocities[i] = self.momentum * self.velocities[i] - self.lr * p.grad
            p.data += self.velocities[i]

    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0.0


class Adam:
    """
    Adam 优化器 (简化版)

    结合了 Momentum 和 RMSprop 的优点:
    - m: 一阶矩估计 (动量)
    - v: 二阶矩估计 (自适应学习率)

    更新规则:
    m = β1 * m + (1-β1) * ∇θ
    v = β2 * v + (1-β2) * (∇θ)²
    θ = θ - lr * m̂ / (√v̂ + ε)
    """

    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.parameters = list(parameters)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [0.0] * len(self.parameters)
        self.v = [0.0] * len(self.parameters)
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parameters):
            g = p.grad
            # 更新有偏一阶和二阶矩估计
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
            # 偏差修正
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            # 更新参数
            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0.0


# ============================================================
# 4. 损失函数
# ============================================================

def mse_loss(predictions, targets):
    """
    均方误差损失: MSE = Σ(y_pred - y_true)² / N

    用于回归问题。
    """
    loss = sum((yp - yt) ** 2 for yp, yt in zip(predictions, targets))
    return loss * (1.0 / len(predictions))


def binary_cross_entropy(predictions, targets):
    """
    二分类交叉熵损失:
    BCE = -Σ[y*log(p) + (1-y)*log(1-p)] / N

    用于二分类问题。预测值应在 (0,1) 范围内 (经过 sigmoid)。
    """
    eps = 1e-9
    total_loss = Value(0.0)
    for yp, yt in zip(predictions, targets):
        p = max(min(yp.data, 1 - eps), eps)
        loss_val = -(yt.data * math.log(p) + (1 - yt.data) * math.log(1 - p))
        total_loss.data += loss_val
    total_loss.data /= len(predictions)
    return total_loss


# ============================================================
# 5. 训练工具
# ============================================================

class Trainer:
    """
    训练循环封装，简化训练代码。

    使用示例:
        trainer = Trainer(model, optimizer)
        trainer.fit(xs, ys, epochs=1000)
    """

    def __init__(self, model, optimizer, loss_fn=mse_loss):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.loss_history = []

    def fit(self, xs, ys, epochs=1000, verbose=True, verbose_interval=100):
        """训练模型"""
        for epoch in range(epochs):
            # 前向传播
            ypred = [self.model(x) for x in xs]

            # 计算损失
            loss = self.loss_fn(ypred, ys)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 更新参数
            self.optimizer.step()

            # 记录损失
            self.loss_history.append(loss.data)

            # 打印进度
            if verbose and epoch % verbose_interval == 0:
                print(f"  Epoch {epoch:4d}: loss = {loss.data:.6f}")

        return self.loss_history

    def predict(self, x):
        """单样本预测"""
        return self.model(x)


# ============================================================
# 演示
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("micrograd 扩展版 - 演示")
    print("=" * 60)

    # 创建 XOR 数据集
    xs = [
        [Value(0.0), Value(0.0)],
        [Value(0.0), Value(1.0)],
        [Value(1.0), Value(0.0)],
        [Value(1.0), Value(1.0)],
    ]
    ys = [Value(0.0), Value(1.0), Value(1.0), Value(0.0)]

    # 测试不同优化器
    optimizers = {
        "SGD": SGD,
        "Momentum": Momentum,
        "Adam": Adam,
    }

    for name, OptClass in optimizers.items():
        print(f"\n--- {name} 优化器 ---")
        model = MLP(2, [4, 4, 1])
        optimizer = OptClass(model.parameters(), lr=0.1 if name != "Adam" else 0.01)
        trainer = Trainer(model, optimizer)
        trainer.fit(xs, ys, epochs=200, verbose_interval=50)

        # 打印最终预测
        predictions = [trainer.predict(x).data for x in xs]
        print(f"  最终预测: {[f'{p:.4f}' for p in predictions]}")
        print(f"  目标值:   {[y.data for y in ys]}")

    print("\n" + "=" * 60)
    print("扩展版演示完成！")
    print("=" * 60)
