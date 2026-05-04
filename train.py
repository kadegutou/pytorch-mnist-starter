import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 超参数
BATCH_SIZE = 64
EPOCHS = 5
LR = 0.001

# 数据预处理：转成张量 + 标准化（MNIST 的均值和标准差）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 加载 MNIST 数据集（第一次会自动下载，约 60MB）
print("Loading MNIST dataset...")
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 定义 CNN 网络
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)   # 输入1通道，输出32通道，3x3卷积
        self.conv2 = nn.Conv2d(32, 64, 3, 1)  # 32 -> 64
        self.fc1 = nn.Linear(9216, 128)       # 全连接层
        self.fc2 = nn.Linear(128, 10)         # 输出10个数字类别

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)            # 2x2 池化
        x = torch.flatten(x, 1)               # 展平
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return torch.log_softmax(x, dim=1)

model = Net()
print(f"Using device: CPU")

optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# 训练循环
loss_history = []
print("Starting training...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()           # 清空梯度
        output = model(data)            # 前向传播
        loss = criterion(output, target) # 计算损失
        loss.backward()                 # 反向传播
        optimizer.step()                # 更新参数
        total_loss += loss.item()
        
        if batch_idx % 100 == 0:
            print(f"  Epoch {epoch+1}/{EPOCHS}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"Epoch {epoch+1}/{EPOCHS} completed. Average Loss: {avg_loss:.4f}")

# 测试准确率
print("Evaluating on test set...")
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for data, target in test_loader:
        output = model(data)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

accuracy = 100. * correct / total
print(f"\nTest Accuracy: {accuracy:.2f}%")

# 画 loss 曲线
plt.plot(loss_history)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.savefig('loss_curve.png')
print("Loss curve saved to loss_curve.png")