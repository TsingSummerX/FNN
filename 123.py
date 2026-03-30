import torch
import torch.nn as nn

layer = nn.Linear(3, 2)  # 输入维度为10，输出维度为5的全连接层
print("权重参数：", layer.weight)  # 权重参数
print("偏置参数：", layer.bias)    # 偏置参数