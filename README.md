import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys

# 设置随机种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

set_seed(42)

# 位置编码 
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# 缩放点积注意力
def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    p_attn = F.softmax(scores, dim=-1)

    if dropout is not None:
        p_attn = dropout(p_attn)

    return torch.matmul(p_attn, value), p_attn

# 多头注意力
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1, kv_merged=False):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.kv_merged = kv_merged  # 实验2.2: K, V合并开关

        # Q, K, V 线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        if not kv_merged:
            self.W_v = nn.Linear(d_model, d_model)
        else:
            # K和V使用同一个矩阵
            self.W_kv = nn.Linear(d_model, d_model)

        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # 线性变换并分割成多头
        Q = self.W_q(query).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)

        if not self.kv_merged:
            K = self.W_k(key).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
            V = self.W_v(value).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        else:
            KV = self.W_kv(key).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
            K = KV
            V = KV  # K和V使用相同的值

        # 计算注意力
        attn_output, _ = scaled_dot_product_attention(Q, K, V, mask, self.dropout)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        return self.W_o(attn_output)

# 位置前馈网络
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

# Transformer编码器层
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_head, d_ff, dropout=0.1, use_residual=True, kv_merged=False):
        super().__init__()
        self.use_residual = use_residual  # 实验2.3: 残差连接开关
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout, kv_merged)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 自注意力子层
        attn_output = self.self_attn(x, x, x, mask)
        if self.use_residual:
            x = self.norm1(x + self.dropout(attn_output))
        else:
            x = self.norm1(self.dropout(attn_output))

        # 前馈网络子层
        ff_output = self.feed_forward(x)
        if self.use_residual:
            x = self.norm2(x + self.dropout(ff_output))
        else:
            x = self.norm2(self.dropout(ff_output))

        return x

# Transformer编码器
class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_head=8, n_layers=6,
                 d_ff=2048, max_len=5000, dropout=0.1, use_residual=True, kv_merged=False):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_head, d_ff, dropout, use_residual, kv_merged)
            for _ in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, mask)

        return x

# Transformer分类模型
class TransformerForClassification(nn.Module):
    def __init__(self, vocab_size, num_classes, d_model=512, n_head=8,
                 n_layers=6, d_ff=2048, max_len=5000, dropout=0.1,
                 use_residual=True, kv_merged=False):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, d_model, n_head, n_layers,
                                          d_ff, max_len, dropout, use_residual, kv_merged)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, mask=None):
        encoder_output = self.encoder(x, mask)
        pooled = encoder_output.mean(dim=1)  # 平均池化
        return self.classifier(pooled)

# 数据集
class TextDataset(Dataset):
    def __init__(self, texts, labels, word2idx, max_len=128):
        self.texts = texts
        self.labels = labels
        self.word2idx = word2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = text.lower().split()[:self.max_len]
        indices = [self.word2idx.get(token, self.word2idx['<unk>']) for token in tokens]
        indices = indices + [self.word2idx['<pad>']] * (self.max_len - len(indices))
        return torch.tensor(indices), torch.tensor(self.labels[idx])

def create_synthetic_dataset(num_samples=10000, vocab_size=1000, max_len=50, num_classes=2):
    """创建合成数据集用于快速实验"""
    np.random.seed(42)
    texts = []
    labels = []

    print(f"  正在生成 {num_samples} 条合成数据...")
    for i in tqdm(range(num_samples), desc="  生成数据", leave=False):
        length = np.random.randint(10, max_len)
        label = np.random.randint(0, num_classes)
        # 根据label生成有差异的文本
        if label == 0:
            tokens = np.random.choice(range(1, vocab_size // 2), length, replace=True)
        else:
            tokens = np.random.choice(range(vocab_size // 2, vocab_size), length, replace=True)
        texts.append(' '.join(map(str, tokens.tolist())))
        labels.append(label)

    # 构建词表
    word2idx = {'<pad>': 0, '<unk>': 1}
    for i in range(2, vocab_size):
        word2idx[str(i)] = i

    print(f"  数据生成完成！词汇表大小: {len(word2idx)}")
    return texts, labels, word2idx

# 训练和评估函数
def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="    训练批次", leave=False)
    for data, target in pbar:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

        pbar.set_postfix({'loss': loss.item(), 'acc': correct / total})

    return total_loss / len(dataloader), correct / total

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in tqdm(dataloader, desc="    评估批次", leave=False):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

    return total_loss / len(dataloader), correct / total

def run_experiment(model_config, exp_name, device, num_epochs=20):
    """运行单个实验"""
    print(f"\n{'=' * 70}")
    print(f"实验: {exp_name}")
    print(f"{'=' * 70}")
    print(f"配置参数:")
    for key, value in model_config.items():
        print(f"  {key}: {value}")

    # 创建数据集
    print("\n[步骤1] 生成合成数据...")
    texts, labels, word2idx = create_synthetic_dataset(
        num_samples=8000, vocab_size=5000, max_len=64, num_classes=4
    )

    # 划分数据集
    print("\n[步骤2] 划分数据集...")
    split = len(texts) // 10
    train_texts, train_labels = texts[2 * split:], labels[2 * split:]
    val_texts, val_labels = texts[split:2 * split], labels[split:2 * split]
    test_texts, test_labels = texts[:split], labels[:split]

    print(f"  训练集: {len(train_texts)} 条")
    print(f"  验证集: {len(val_texts)} 条")
    print(f"  测试集: {len(test_texts)} 条")

    train_dataset = TextDataset(train_texts, train_labels, word2idx, max_len=64)
    val_dataset = TextDataset(val_texts, val_labels, word2idx, max_len=64)
    test_dataset = TextDataset(test_texts, test_labels, word2idx, max_len=64)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # 创建模型
    print("\n[步骤3] 创建模型...")
    model = TransformerForClassification(
        vocab_size=5000,
        num_classes=4,
        d_model=model_config.get('d_model', 256),
        n_head=model_config.get('n_head', 8),
        n_layers=model_config.get('n_layers', 4),
        d_ff=model_config.get('d_ff', 1024),
        dropout=0.1,
        use_residual=model_config.get('use_residual', True),
        kv_merged=model_config.get('kv_merged', False)
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss()

    # 训练
    print(f"\n[步骤4] 开始训练 ({num_epochs} 个epoch)...")
    best_val_acc = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    epoch_pbar = tqdm(range(num_epochs), desc="训练进度", unit="epoch")
    for epoch in epoch_pbar:
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        epoch_pbar.set_postfix({
            'train_loss': f'{train_loss:.4f}',
            'train_acc': f'{train_acc:.4f}',
            'val_acc': f'{val_acc:.4f}'
        })

    # 测试
    print("\n[步骤5] 在测试集上评估...")
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print(f"\n{'=' * 70}")
    print(f"实验结果 - {exp_name}")
    print(f"{'=' * 70}")
    print(f"最佳验证准确率: {best_val_acc:.4f}")
    print(f"测试准确率: {test_acc:.4f}")
    print(f"最终训练损失: {train_losses[-1]:.4f}")
    print(f"最终验证损失: {val_losses[-1]:.4f}")

    return {
        'name': exp_name,
        'test_acc': test_acc,
        'best_val_acc': best_val_acc,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs
    }

# 主实验
def main():
    print("\n" + "=" * 70)
    print("Transformer 消融实验")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    if device == 'cpu':
        print("注意: 使用CPU训练，速度可能较慢，请耐心等待...")

    # 实验1: 基线模型（完整Transformer）
    baseline_config = {
        'd_model': 256,
        'n_head': 8,
        'n_layers': 4,
        'd_ff': 1024,
        'use_residual': True,
        'kv_merged': False
    }

    # 实验2: K, V合并（去掉V矩阵）
    kv_merged_config = {
        'd_model': 256,
        'n_head': 8,
        'n_layers': 4,
        'd_ff': 1024,
        'use_residual': True,
        'kv_merged': True
    }

    # 实验3: 不使用残差连接
    no_residual_config = {
        'd_model': 256,
        'n_head': 8,
        'n_layers': 4,
        'd_ff': 1024,
        'use_residual': False,
        'kv_merged': False
    }

    # 运行实验
    results = []

    results.append(run_experiment(baseline_config, "基线模型 (完整Transformer)", device, num_epochs=20))
    results.append(run_experiment(kv_merged_config, "消融实验: K,V合并 (去掉V矩阵)", device, num_epochs=20))
    results.append(run_experiment(no_residual_config, "消融实验: 无残差连接", device, num_epochs=20))

    # 打印结果汇总（仅数值，无分析）
    print("\n" + "=" * 70)
    print("实验结果汇总")
    print("=" * 70)
    print(f"{'实验名称':<35} {'最佳验证准确率':<20} {'测试准确率':<15}")
    print("-" * 70)
    for r in results:
        print(f"{r['name']:<35} {r['best_val_acc']:.4f}{'':<15} {r['test_acc']:.4f}")

    # 显示图表（不保存）
    print("\n[步骤6] 生成可视化图表...")
    try:
        # 创建包含两个子图的图形
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 左图：验证准确率曲线
        colors = ['blue', 'orange', 'green']
        markers = ['o', 's', '^']
        for i, r in enumerate(results):
            axes[0].plot(r['val_accs'], label=r['name'], linewidth=2,
                         color=colors[i], marker=markers[i], markevery=5, markersize=6)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Validation Accuracy', fontsize=12)
        axes[0].set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
        axes[0].legend(loc='lower right', fontsize=9)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim([0, 1])
        axes[0].set_xlim([0, len(results[0]['val_accs'])])

        # 右图：验证损失曲线
        for i, r in enumerate(results):
            axes[1].plot(r['val_losses'], label=r['name'], linewidth=2,
                         color=colors[i], marker=markers[i], markevery=5, markersize=6)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Validation Loss', fontsize=12)
        axes[1].set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
        axes[1].legend(loc='upper right', fontsize=9)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xlim([0, len(results[0]['val_losses'])])

        plt.tight_layout()

        # 创建柱状图
        fig2, ax = plt.subplots(figsize=(10, 6))
        names = [r['name'] for r in results]
        test_accs = [r['test_acc'] for r in results]
        val_accs = [r['best_val_acc'] for r in results]

        x = np.arange(len(names))
        width = 0.35

        bars1 = ax.bar(x - width / 2, val_accs, width, label='Best Validation Accuracy', color='skyblue')
        bars2 = ax.bar(x + width / 2, test_accs, width, label='Test Accuracy', color='lightcoral')

        ax.set_xlabel('Model Configuration', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # 在柱子上添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=9)

        plt.tight_layout()

        # 显示图表
        plt.show()
        print(f"  图表已显示（未保存到文件）")

    except Exception as e:
        print(f"  图表生成失败: {e}")
        print(f"  请确保已安装matplotlib: pip install matplotlib")

if __name__ == "__main__":
    main()
