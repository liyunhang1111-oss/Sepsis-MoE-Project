import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import warnings
# 1. RTX 5060 Ti / CUDA 12.8 
warnings.filterwarnings("ignore")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
# 2. 数据加载
class SepsisDataset(Dataset):
    def __init__(self, x_path, y_path):
        self.X = np.load(x_path)
        self.y = np.load(y_path)
        if len(self.y.shape) == 1: self.y = self.y.reshape(-1, 1)

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.X[idx]), torch.FloatTensor(self.y[idx])
# 3. MoE 模型架构 
class SepsisMoE(nn.Module):
    def __init__(self, input_dim=44, hidden_dim=64, num_experts=4):
        super(SepsisMoE, self).__init__()
        self.num_experts = num_experts

        # 专家网络：增加 dropout 参数
        self.experts = nn.ModuleList([
            nn.LSTM(input_dim, hidden_dim, batch_first=True,
                    bidirectional=True, dropout=0.3, num_layers=2)  # 增加层数并加入Dropout
            for _ in range(num_experts)
        ])

        self.gating_network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32), 
            nn.ReLU(),
            nn.Dropout(0.2),  
            nn.Linear(32, num_experts),
            nn.Softmax(dim=-1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        gate_weights = self.gating_network(x[:, -1, :])
        expert_outputs = []
        for i in range(self.num_experts):
            lstm_out, _ = self.experts[i](x)
            expert_outputs.append(lstm_out[:, -1, :])

        expert_outputs = torch.stack(expert_outputs, dim=1)
        combined_repr = torch.bmm(gate_weights.unsqueeze(1), expert_outputs).squeeze(1)
        logits = self.classifier(combined_repr)
        return logits, gate_weights
def get_load_balancing_loss(gate_weights):
    avg_weights = gate_weights.mean(0)
    return torch.mean((avg_weights - 1.0 / gate_weights.size(1)) ** 2)
# 4. 训练主程序
def train_model():
    base_path = r'D:\YANJIU\SPESISandMOE'
    device = torch.device("cuda")
    input_dim = 44
    batch_size = 256
    epochs = 100  
    lr = 0.0005  
    patience = 7  
    lb_lambda = 0.1
    train_set = SepsisDataset(os.path.join(base_path, 'X_train.npy'), os.path.join(base_path, 'y_train.npy'))
    val_set = SepsisDataset(os.path.join(base_path, 'X_val.npy'), os.path.join(base_path, 'y_val.npy'))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, pin_memory=True)
    model = SepsisMoE(input_dim=input_dim, num_experts=4).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(device))
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)  # 增加 L2 正则化
    best_val_loss = float('inf')
    early_stop_counter = 0
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device, non_blocking=True), batch_y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits, gate_weights = model(batch_x)
            loss = criterion(logits, batch_y) + lb_lambda * get_load_balancing_loss(gate_weights)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                v_logits, _ = model(vx)
                val_loss += criterion(v_logits, vy).item()
        avg_val = val_loss / len(val_loader)
        avg_train = train_loss / len(train_loader)
        print(f"Epoch [{epoch + 1:02d}] Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), os.path.join(base_path, 'best_moe_model.pth'))
            early_stop_counter = 0
            print("保存当前最优模型。")
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"--- 触发早停：Val Loss 已连续 {patience} 轮未下降，训练提前结束 ---")
                break
    print(f"\n训练完成最优 Val Loss: {best_val_loss:.4f}")
if __name__ == "__main__":
    train_model()
