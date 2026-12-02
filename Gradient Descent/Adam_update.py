import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def adam_optimizer(X, y, lr=0.1, epochs=200, beta1=0.9, beta2=0.999, epsilon=1e-8):
    """用 Adam 优化线性模型 y = wX + b 的均方误差。"""
    # 初始化参数
    w, b = 0.0, 0.0
    n = len(X)

    # Adam 的一阶矩（动量）和二阶矩（梯度平方的移动平均）
    m_w, v_w = 0.0, 0.0
    m_b, v_b = 0.0, 0.0

    # 记录初始参数和损失
    history = {'w': [w], 'b': [b], 'loss': [np.mean((w * X + b - y) ** 2)]}
    print_step = max(1, epochs // 100)

    for epoch in range(epochs):
        t = epoch + 1  # Adam 的偏差校正从第 1 步开始

        # 1. 计算当前预测值和均方误差梯度
        y_pred = w * X + b
        dw = (2 / n) * np.sum((y_pred - y) * X)
        db = (2 / n) * np.sum(y_pred - y)

        # 2. 更新一阶矩和二阶矩
        m_w = beta1 * m_w + (1 - beta1) * dw
        m_b = beta1 * m_b + (1 - beta1) * db
        v_w = beta2 * v_w + (1 - beta2) * (dw ** 2)
        v_b = beta2 * v_b + (1 - beta2) * (db ** 2)

        # 3. 校正一阶矩和二阶矩的初始偏差
        m_w_hat = m_w / (1 - beta1 ** t)
        m_b_hat = m_b / (1 - beta1 ** t)
        v_w_hat = v_w / (1 - beta2 ** t)
        v_b_hat = v_b / (1 - beta2 ** t)

        # 4. 使用 Adam 公式更新参数
        w -= lr * m_w_hat / (np.sqrt(v_w_hat) + epsilon)
        b -= lr * m_b_hat / (np.sqrt(v_b_hat) + epsilon)

        current_loss = np.mean((w * X + b - y) ** 2)
        history['w'].append(w)
        history['b'].append(b)
        history['loss'].append(current_loss)

        if epoch % print_step == 0:
            print(f"迭代 {epoch:5d}: w={w:.4f}, b={b:.4f}, loss={current_loss:.4f}")

    return history


if __name__ == '__main__':
    # 与房价预测示例相同的数据：面积单位为百平方米，房价单位为万元
    np.random.seed(42)
    n_samples = 100
    areas_m2 = np.random.uniform(90, 150, n_samples)
    areas = areas_m2 / 100
    prices = 250 * areas + 30 + np.random.randn(n_samples) * 15

    # Adam 往往能以更少的训练轮数收敛
    history = adam_optimizer(areas, prices, lr=0.1, epochs=50000)
    print(f"\n最终结果：房价 = {history['w'][-1] / 100:.3f} × 面积(平米) + {history['b'][-1]:.2f}")




    # 可视化展示
    # 创建一个 1 行 3 列的子图布局
    fig,axes = plt.subplots(1, 3, figsize=(15,5))

    # 绘制房屋数据散点
    axes[0].scatter(areas_m2, prices, s=60, alpha=0.7, label='房屋数据')

    # 绘制拟合曲线
    x_line = np.linspace(85, 155, 100)  # 在(85,100) 区间生成 100 个等距的点
    y_line = (history['w'][-1]/100) * x_line + history['b'][-1]  # 计算拟合曲线 y 值
    axes[0].plot(x_line, y_line, color='coral', lw=2,
                label=f'拟合：y={history["w"][-1]/100:.3f}x + {history["b"][-1]:.1f}')
    axes[0].set_xlabel('面积（平方）', fontsize=12)
    axes[0].set_ylabel('房价（万）', fontsize=12)
    axes[0].set_title('房价预测模型', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 跳过前 100个迭代，避免初始值对收敛过程演示的干扰
    skip = 100

    ### 绘制参数收敛过程

    # 绘制 w 目标值水平线
    axes[1].axhline(250, color='steelblue', ls='--', alpha=0.5)
    # 绘制 w 收敛过程
    axes[1].plot(history['w'][skip:], color='steelblue', lw=2, label='w（目标：250）')

    # 绘制 b 目标值水平线
    axes[1].axhline(30, color='darkorange', ls='--', alpha=0.5)
    # 绘制 b 收敛过程
    axes[1].plot(history['b'][skip:], color='darkorange', lw=2, label='b（目标：30）')

    axes[1].set_xlabel('迭代次数', fontsize=12)
    axes[1].set_ylabel('参数值', fontsize=12)
    axes[1].set_title('参数收敛过程', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # 绘制损失函数下降过程
    axes[2].plot(history['loss'][skip:], color='orangered', lw=2)
    axes[2].set_xlabel('迭代次数', fontsize=12)
    axes[2].set_ylabel('损失（MSE）', fontsize=12)
    axes[2].set_title('损失函数下降', fontsize=14)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
