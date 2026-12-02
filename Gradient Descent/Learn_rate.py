import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# 核心逻辑
def gradient_descent_1d(start_x, lr, n_steps=15):
    """在 f(x)=x² 上做梯度下降"""
    trajectory = [start_x]
    x = start_x
    for _ in range(n_steps):
        grad = 2 * x              # f'(x) = 2x
        x = x - lr * grad         # 参数更新
        trajectory.append(x)
        if abs(x) > 500:          # 已经爆炸，提前停止
            break
    return trajectory


# =========== 四种学习率对比 ===========
x0 = 4.0
configs = [
    (0.05, '太小：蜗牛爬坡', 'steelblue'),
    (0.3, '合适：稳步收敛', 'seagreen'),
    (0.9, '偏大：剧烈震荡', 'orange'),
    (1.1, '过大：梯度爆炸', 'crimson'),
]

# ---------- 图1：参数值随迭代变化 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, (lr, title, color) in zip(axes.flatten(), configs):
    traj = gradient_descent_1d(x0, lr)
    ax.plot(range(len(traj)), traj, 'o-', color=color, markersize=5)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='最优点 x=0')
    ax.set_title(f'lr={lr} — {title}', fontsize=12)
    ax.set_xlabel('迭代次数')
    ax.set_ylabel('参数 x')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle('学习率对梯度下降的影响（参数变化）', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()


# ---------- 图2：在损失曲线上可视化轨迹 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
x_curve = np.linspace(-8, 8, 300)
 
for ax, (lr, title, color) in zip(axes.flatten(), configs):
    traj = gradient_descent_1d(x0, lr, n_steps=10)
    # 只保留图中能看清的点
    traj_plot = [x for x in traj if abs(x) <= 10]

    ax.plot(x_curve, x_curve**2, 'k-', alpha=0.2, linewidth=2)
    ax.plot(traj_plot, [x**2 for x in traj_plot], 'o-',
            color=color, markersize=6)

    # 箭头连接每一步
    for i in range(len(traj_plot) - 1):
        ax.annotate('', xy=(traj_plot[i + 1], traj_plot[i + 1]**2),
                    xytext=(traj_plot[i], traj_plot[i]**2),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

    ax.set_title(f'lr={lr} — {title}', fontsize=12)
    ax.set_xlim(-9, 9)
    ax.set_xlabel('参数 x')
    ax.set_ylabel('损失 f(x) = x^2')
    ax.grid(True, alpha=0.3)

plt.suptitle('学习率对梯度下降的影响（损失曲面轨迹）', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
