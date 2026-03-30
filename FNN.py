import torch #深度学习框架核心库，用于张量运算、自动求导和模型构建
import torch.nn as nn   #神经网络模块，包含各种层（Linear全连接层）、损失函数和激活函数等
import torch.optim as optim #优化器模块，提供各种优化算法如SGD、Adam等
from torch.utils.data import DataLoader, TensorDataset  #数据加载工具，DataLoader用于批量加载数据（如把数据分成小批次batch、打乱顺序shuffle），TensorDataset用于将特征和标签打包成数据集对象
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split    #数据集加载和划分工具，load_diabetes用于加载糖尿病数据集，train_test_split用于将数据集划分为训练集、验证集和测试集
import matplotlib.pyplot as plt #数据可视化库，用于绘制训练过程中的损失曲线等图表
import numpy as np  #数值计算库，提供高效的数组操作和数学函数，常用于处理数据和计算损失等数值任务

# 1. 加载数据
diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target

# 2. 划分数据集 (4:1 划分训练验证集和测试集)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 再将剩余数据 (X_temp) 按 4:1 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

# 3. 转换为 PyTorch 的 Tensor 格式
# 特征转为 float32，标签转为 float32 且形状调整为 (样本数(-1让pytorch自动推断), 1)
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 4. 创建 DataLoader (用于实现批量训练 Batch)
batch_size = 32
train_dataset = TensorDataset(X_train_t, y_train_t)
# shuffle=True 打乱数据，有助于模型收敛
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True) 

print(f"训练集样本: {len(X_train)}, 验证集样本: {len(X_val)}, 测试集样本: {len(X_test)}")


#建立神经网络模型，支持动态调整网络深度、隐藏层大小和激活函数类型
class FlexibleFNN(nn.Module):

    def __init__(self, input_dim=10, hidden_layers=1, hidden_dim=64, activation='relu'):
        super(FlexibleFNN, self).__init__()
        
        # 定义激活函数字典
        act_dict = {
            'relu': nn.ReLU(),
            'sigmoid': nn.Sigmoid(),
            'tanh': nn.Tanh(),
            'leakyrelu': nn.LeakyReLU(),
            'swish': nn.SiLU() # PyTorch 中 Swish 通常用 SiLU 实现
        }
        act_fn = act_dict[activation.lower()]
        
        layers = []
        current_dim = input_dim
        
        # 动态添加隐藏层
        for _ in range(hidden_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(act_fn)
            current_dim = hidden_dim
            
        # 最后一层：输出层 (回归任务，输出维度为 1，不需要激活函数)
        layers.append(nn.Linear(current_dim, 1))
        
        # nn.Sequential 可以将列表中的层按顺序串联起来
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# 训练函数，包含训练过程中的损失记录和基于验证集表现保存最佳模型权重的机制
def train_model(model, train_loader, X_val, y_val, lr=0.001, epochs=150):
    # 定义损失函数：均方误差 MSE
    criterion = nn.MSELoss()
    # 定义优化器：Adam 是目前最常用的优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_weights = None
    
    for epoch in range(epochs):
        model.train() # 开启训练模式
        batch_losses = []
        
        # 遍历每一个 batch
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()         # 1. 清空上一步的残余梯度
            outputs = model(batch_X)      # 2. 前向传播：让模型预测
            loss = criterion(outputs, batch_y) # 3. 计算预测值和真实值的差异
            loss.backward()               # 4. 反向传播：计算梯度
            optimizer.step()              # 5. 更新权重参数
            
            batch_losses.append(loss.item())
            
        # 记录平均训练损失
        epoch_train_loss = np.mean(batch_losses)
        train_losses.append(epoch_train_loss)
        
        # 在验证集上评估
        model.eval() # 开启评估模式 (关闭 Dropout 等)
        with torch.no_grad(): # 验证阶段不需要计算梯度，节省内存
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val).item()
            val_losses.append(val_loss)
            
        # 保存基于验证集表现最好的模型参数
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # 使用 copy 防止引用同一内存地址
            import copy
            best_model_weights = copy.deepcopy(model.state_dict())
            
    # 加载表现最好的权重
    model.load_state_dict(best_model_weights)
    return train_losses, val_losses, model


# 实验1：不同网络深度的影响
depths = [1, 2, 3]
results_depth = {}

for d in depths:
    print(f"正在训练 {d} 层隐藏层的网络...")
    # 实例化模型：隐藏层大小设为 64，激活函数默认 ReLU
    model = FlexibleFNN(hidden_layers=d, hidden_dim=64)
    # 训练模型
    t_loss, v_loss, best_model = train_model(model, train_loader, X_val_t, y_val_t, lr=0.005, epochs=150)
    
    # 在测试集上评估最终性能
    best_model.eval()
    with torch.no_grad():
        test_pred = best_model(X_test_t)
        test_loss = nn.MSELoss()(test_pred, y_test_t).item()
        
    results_depth[d] = {
        'train': t_loss,
        'val': v_loss,
        'test_loss': test_loss
    }
    print(f"-> 测试集 MSE 损失: {test_loss:.2f}\n")

# 画图分析
plt.figure(figsize=(10, 6))
for d in depths:
    plt.plot(results_depth[d]['train'], label=f'{d} Layers - Train', linestyle='--')
    plt.plot(results_depth[d]['val'], label=f'{d} Layers - Val', linestyle='-')

plt.xlabel('Epochs')
plt.ylabel('MSE Loss')
plt.title('Impact of Network Depth on Training/Validation Loss')
plt.legend()
plt.grid(True)
plt.show()



# ==========================================
# 实验2：不同学习率的影响 (内联训练循环版本)
# ==========================================

learning_rates = [0.1, 0.01, 0.001, 0.0001]
results_lr = {}

for lr in learning_rates:
    print(f"正在测试学习率: {lr} ...")
    # 初始化模型
    model = FlexibleFNN(hidden_layers=2, hidden_dim=64)
    
    # 局部初始化优化器和损失函数
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses, val_losses, test_losses = [], [], []
    best_val_loss = float('inf')
    best_model_weights = None
    
    # 直接在实验2内部进行200轮的训练循环
    for epoch in range(200):
        model.train()
        batch_losses = []
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
            
        train_losses.append(np.mean(batch_losses))
        
        # 评估阶段 (记录验证集和测试集)
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
            val_losses.append(val_loss)
            
            test_loss = criterion(model(X_test_t), y_test_t).item()
            test_losses.append(test_loss)
            
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            import copy
            best_model_weights = copy.deepcopy(model.state_dict())
            
    # 加载当前学习率下表现最好的权重
    model.load_state_dict(best_model_weights)
    
    # 将包含测试集loss在内的所有数据存入字典
    results_lr[lr] = {
        'train': train_losses,
        'val': val_losses,
        'test': test_losses
    }

print("实验2训练完成！正在绘制对比图...\n")

# 画图分析 (使用 2x2 子图)
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for i, lr in enumerate(learning_rates):
    ax = axes[i]
    ax.plot(results_lr[lr]['train'], label='Train Loss', linestyle='-', color='tab:blue')
    ax.plot(results_lr[lr]['val'], label='Val Loss', linestyle='--', color='tab:orange')
    ax.plot(results_lr[lr]['test'], label='Test Loss', linestyle=':', color='tab:green', linewidth=2)
    
    ax.set_title(f'Learning Rate = {lr}', fontsize=12)
    ax.set_xlabel('Epochs')
    ax.set_ylabel('MSE Loss')
    ax.legend()
    ax.grid(True)
    
    # 限制过大LR的Y轴
    if lr == 0.1:
        ymax = max(results_lr[lr]['val'][10:])
        ax.set_ylim(0, ymax * 1.5)

plt.suptitle('Experiment 2: Effect of Learning Rate (Train/Val/Test Loss)', fontsize=16)
plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.show()


# 实验3：不同激活函数的影响
# 注意：这里的名字要和 FlexibleFNN 中定义的字典键名一致
activations = ['sigmoid', 'tanh', 'relu', 'leakyrelu', 'swish']
results_act = {}

for act in activations:
    print(f"正在测试激活函数: {act.upper()} ...")
    # 固定网络结构：2层隐藏层，指定激活函数
    model = FlexibleFNN(hidden_layers=2, hidden_dim=64, activation=act)
    
    # 训练模型 (固定学习率 lr=0.001)
    t_loss, v_loss, best_model = train_model(
        model, train_loader, X_val_t, y_val_t, 
        lr=0.001, epochs=150
    )
    
    results_act[act] = {
        'train': t_loss,
        'val': v_loss
    }

print("激活函数实验训练完成！正在绘制对比图...")

# 画图分析 (同样以训练集 Loss 为例)
plt.figure(figsize=(10, 6))
for act in activations:
    plt.plot(results_act[act]['train'], label=f'Activation = {act.upper()}')

plt.xlabel('Epochs (训练轮数)')
plt.ylabel('MSE Loss (均方误差)')
plt.title('Impact of Activation Functions on Training Loss')
plt.legend()
plt.grid(True)
plt.show()