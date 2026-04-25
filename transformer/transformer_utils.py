"""
transformer_utils.py

描述:   定义 Transformer 回归模型 (TransformerRegressor) 及高级训练/预测接口
       (TimeSeriesPredictor)，提供 fit() 训练循环与 predict() 推理方法。
作者:   Minghui Zhang
创建:   2025-03
最后修改: 2026-04-25
"""

import torch
import torch.nn as nn
import torch.optim as optim
import math
import time  # 新增：用于计算耗时
from tqdm import tqdm  # 新增：用于显示精美的进度条
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# 1. 核心网络架构 (保持不变，作为底层基础)
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerRegressor(nn.Module):
    def __init__(self, input_dim, d_model=128, num_heads=4, num_layers=2, d_ff=256, dropout=0.1):
        super().__init__()
        self.input_linear = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff, 
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.regressor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, x):
        x = self.input_linear(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1) 
        return self.regressor(x)

# ==========================================
# 2. 高级接口封装 (抽象训练与预测逻辑)
# ==========================================
class TimeSeriesPredictor:
    """
    高度封装的 Transformer 回归器接口。
    隐藏了 DataLoader、Optimizer、Loss 计算以及 Epoch 循环等底层细节。
    """
    def __init__(self, input_dim, lr=0.001, device=None):
        # 自动检测并使用 GPU/CPU
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TransformerRegressor(input_dim=input_dim).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        print(f"[*] 模型已初始化，运行设备: {self.device}")

    def fit(self, X_train, y_train, batch_size=512, epochs=50, log_interval=10):#batch size调大了
        """
        训练接口：直接传入张量数据即可启动训练
        """
        # 内部自动打包数据
        dataset = TensorDataset(X_train.to(self.device), y_train.to(self.device))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        print("[*] 开始训练网络...")

        # 记录训练开始时间
        start_time = time.time()
        
        # 使用 tqdm 包装 epochs 循环
        # desc 设置进度条前缀名字，unit 设置进度条单位
        epoch_pbar = tqdm(range(epochs), desc="Training", unit="epoch")
        
        for epoch in epoch_pbar:
            total_loss = 0.0
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                preds = self.model(batch_X)
                loss = self.criterion(preds, batch_y)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            # 实时将当前 Epoch 的 Loss 更新到进度条的尾部！
            epoch_pbar.set_postfix({'MSE Loss': f'{avg_loss:.4f}'})

            if (epoch + 1) % log_interval == 0:
                tqdm.write(f"    Epoch [{epoch+1:03d}/{epochs:03d}] | 均方误差 (MSE): {avg_loss:.4f}")

        # 计算并打印总耗时
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"[*] 🎉 训练圆满完成！总耗时: {elapsed_time:.2f} 秒\n")

    def predict(self, X_test):
        """
        预测接口：传入新数据，直接返回预测数值
        """
        self.model.eval()
        X_test = X_test.to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_test)
            
        return predictions.cpu() # 将结果送回 CPU 方便后续处理

