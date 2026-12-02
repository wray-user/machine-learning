import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
n_samples = 100

# 生成随机面积（90～150 平方米），转换为百平方米
areas_m2 = np.random.uniform(90, 150, n_samples)
areas = areas_m2 / 100

# 生成房价（加入随机噪声），单位：万元
prices = 250 * areas + 30 + np.random.randn(n_samples) * 15

print(f"房屋数量：{len(areas)} 套")
print(f"面积范围：{areas_m2.min():.1f} - {areas_m2.max():.1f} 平米（{areas.min():.2f} - {areas.max():.2f} 百平）")
print(f"价格范围：{prices.min():.1f} - {prices.max():.1f} 万")
print("真实规律：房价 = 2.5 × 面积(平米) + 30")



# 梯度下降算法（手写）
def gradient_descent (X, y, lr=0.1, epochs=200):
    
    
    # 初始化参数
    w, b = 0.0, 0.0 
    n = len(X)

    # 初始化历史记录，使用记录初始参数和损失
    history = {'w': [w], 'b': [b], 'loss': [np.mean((w*X + b -y) **2)]}

    # 进行迭代训练，更新参数
    for epoch in range(epochs):
        # 计算当前预测值
        y_pred = w * X + b

        # 计算参数 w 梯度
        dw = (2/n) * np.sum((y_pred - y) * X )
        # 计算参数 b 的梯度
        db = (2/n) * np.sum(y_pred - y)  

        # 使用学习率来更新参数
        w -= lr * dw 
        b -= lr * db 

        # 记录参数和损失
        history['w'].append(w)
        history['b'].append(b)  
        history['loss'].append(np.mean((y_pred - y) **2))

        # 每隔 1% 训练轮数，打印一次进展
        if epoch % (epochs/100) == 0: 
            print(f"迭代{epoch:3d}: w={w:.2f}, b={b:.2f}, loss={history['loss'][-1]:.2f}")
        
    return history
    

history = gradient_descent(areas, prices, lr=0.01, epochs=100000)
print(f"\n最终结果：房价 = {history['w'][-1]/100:.3f} x 面积（平米） + {history['b'][-1]:.2f}")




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
