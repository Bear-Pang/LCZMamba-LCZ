import os
import sys
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, cohen_kappa_score
import multiprocessing

# 多进程启动方式（避免数据加载冲突）
multiprocessing.set_start_method('spawn', force=True)

# --- 自定义模块导入 ---
from tools.early_stop import EarlyStopping
from tools.common_tools import set_seed
from tools.lion_pytorch import Lion
from tools.sam import SAM
from tools.SO2SAT_dataset_sen1sen2 import SO2SAT_dataset
from model.KAN import KAN, KANLinear


# --- 模型定义 ---
class SpatialGlobalFeatureExtractor(nn.Module):
    def __init__(self, in_channels, patch_dim=64):
        super().__init__()
        out_channels1 = patch_dim // 3
        out_channels2 = patch_dim // 3
        out_channels3 = patch_dim - out_channels1 - out_channels2

        self.conv1 = nn.Conv2d(in_channels, out_channels1, kernel_size=1, padding=0)
        self.conv3 = nn.Conv2d(in_channels, out_channels2, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(in_channels, out_channels3, kernel_size=5, padding=2)
        self.bn = nn.BatchNorm2d(patch_dim)
        self.patch_conv = nn.Conv2d(patch_dim, patch_dim, kernel_size=8, stride=8)
        self.flatten = nn.Flatten(start_dim=2)
        self.kan_align = KANLinear(patch_dim, patch_dim)

    def forward(self, x, update_grid=False):
        f1, f3, f5 = self.conv1(x), self.conv3(x), self.conv5(x)
        f_multi = self.bn(torch.cat([f1, f3, f5], dim=1))
        patch = self.flatten(self.patch_conv(f_multi)).permute(0, 2, 1)

        if update_grid:
            batch_size, num_patches, _ = patch.shape
            patch_flat_for_update = patch.reshape(batch_size * num_patches, -1)
            self.kan_align.update_grid(patch_flat_for_update)

        batch_size, num_patches, _ = patch.shape
        patch_flat = patch.reshape(batch_size * num_patches, -1)
        kan_out_flat = self.kan_align(patch_flat)
        kan_out = kan_out_flat.reshape(batch_size, num_patches, -1)

        return kan_out


class SpectralGlobalFeatureExtractor(nn.Module):
    def __init__(self, sar_channels=8, ms_channels=10, spectral_dim=128):
        super().__init__()
        self.in_features = sar_channels + ms_channels
        self.kan_spectral = KANLinear(self.in_features, spectral_dim)
        self.seq_downsample = nn.Conv1d(self.in_features, self.in_features,
                                        kernel_size=8, stride=8, padding=4, groups=self.in_features)

    def forward(self, sar, ms, update_grid=False):
        x_combined = torch.cat([sar, ms], dim=1)
        x_flatten = x_combined.flatten(start_dim=2)
        x_downsampled = self.seq_downsample(x_flatten)
        x_flatten = x_downsampled.permute(0, 2, 1)

        if update_grid:
            batch_size, num_samples, _ = x_flatten.shape
            x_flatten_2d = x_flatten.reshape(batch_size * num_samples, -1)
            self.kan_spectral.update_grid(x_flatten_2d)

        batch_size, num_samples, _ = x_flatten.shape
        x_kan_in = x_flatten.reshape(batch_size * num_samples, self.in_features)
        x_kan_out = self.kan_spectral(x_kan_in)
        x_kan_out_3d = x_kan_out.reshape(batch_size, num_samples, -1)

        return x_kan_out_3d


# Mamba模块
try:
    from mamba_ssm import Mamba
except ImportError:
    print("警告: 未安装mamba-ssm，将使用线性层替代！请运行 'pip install mamba-ssm'")


    class Mamba(nn.Module):
        def __init__(self, d_model, d_state, d_conv, expand):
            super().__init__()
            self.linear = nn.Linear(d_model, d_model)

        def forward(self, x):
            return self.linear(x)


class MultiPathMambaBlock(nn.Module):
    def __init__(self, d_model=128, n_layers=2, dropout=0.1):
        super().__init__()
        self.mamba = nn.Sequential(*[
            Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)
            for _ in range(n_layers)
        ])
        self.gate_proj = nn.Linear(3 * d_model, 3)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, L, D = x.shape

        path_forward = x
        path_backward = x.flip(dims=[1])
        shuffle_idx = torch.randperm(L, device=x.device)
        path_shuffle = x[:, shuffle_idx, :]

        out_forward = self.mamba(path_forward)
        out_backward = self.mamba(path_backward).flip(dims=[1])
        out_shuffle = self.mamba(path_shuffle)
        out_shuffle = out_shuffle[:, torch.argsort(shuffle_idx), :]

        combined = torch.cat([out_forward, out_backward, out_shuffle], dim=-1)
        combined_global = combined.mean(dim=1)
        gate_logits = self.gate_proj(combined_global)
        gate_weights = torch.softmax(gate_logits, dim=-1)

        out = (
                gate_weights[:, 0].unsqueeze(1).unsqueeze(-1) * out_forward +
                gate_weights[:, 1].unsqueeze(1).unsqueeze(-1) * out_backward +
                gate_weights[:, 2].unsqueeze(1).unsqueeze(-1) * out_shuffle
        )

        return self.layer_norm(out)


# 辅助模块
class UncertaintyEstimator(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.kan1 = KANLinear(input_dim, hidden_dim)
        self.kan2 = KANLinear(hidden_dim, 1)

    def forward(self, x):
        x = x.mean(dim=1)
        x = torch.relu(self.kan1(x))
        sigma = torch.exp(self.kan2(x)) + 1e-6
        return sigma


class AbsolutePositionEncoding(nn.Module):
    def __init__(self, d_model, max_len=20000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        B, L, D = x.shape
        pos_enc = self.pe[:L].unsqueeze(0).expand(B, -1, -1)
        return x + pos_enc


class LocalContextPath(nn.Module):
    def __init__(self, d_model, window_sizes=[3, 5]):
        super().__init__()
        self.window_sizes = window_sizes
        self.convs = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=ws, padding=ws // 2) for ws in window_sizes])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, L, C = x.shape
        x_permuted = x.permute(0, 2, 1)
        outputs = [conv(x_permuted).permute(0, 2, 1) for conv in self.convs]
        out_sum = sum(outputs)

        if out_sum.shape[1] != L:
            out_sum = out_sum[:, :L, :]

        return self.norm(out_sum)


# LCZMamba模型
class LCZMamba(nn.Module):
    def __init__(self, sar_channels=8, ms_channels=10, spatial_patch_dim=64, spectral_dim=128,
                 mamba_d_model=128, mamba_layers=2, num_classes=17):
        super().__init__()
        self.spatial_sar = SpatialGlobalFeatureExtractor(in_channels=sar_channels, patch_dim=spatial_patch_dim)
        self.spatial_ms = SpatialGlobalFeatureExtractor(in_channels=ms_channels, patch_dim=spatial_patch_dim)
        self.spectral_extractor = SpectralGlobalFeatureExtractor(sar_channels, ms_channels, spectral_dim)

        self.fuse_dim = mamba_d_model
        self.sar_uncertainty_estimator = UncertaintyEstimator(input_dim=spatial_patch_dim)
        self.ms_uncertainty_estimator = UncertaintyEstimator(input_dim=spatial_patch_dim)
        self.spatial_proj = nn.Linear(spatial_patch_dim, self.fuse_dim)
        self.spectral_proj = nn.Linear(spectral_dim, self.fuse_dim)
        self.absolute_pos_enc = AbsolutePositionEncoding(d_model=self.fuse_dim)
        self.mamba_block = MultiPathMambaBlock(d_model=self.fuse_dim, n_layers=mamba_layers)
        self.local_context_path = LocalContextPath(d_model=self.fuse_dim)
        self.multi_path_attention = nn.MultiheadAttention(embed_dim=self.fuse_dim, num_heads=4, batch_first=True)
        self.attention_norm = nn.LayerNorm(self.fuse_dim)

        self.classifier = nn.Sequential(
            nn.Linear(self.fuse_dim, self.fuse_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.fuse_dim // 2, num_classes)
        )

    def forward(self, sar, ms, update_grid=False):
        spatial_sar_feat = self.spatial_sar(sar, update_grid=update_grid)
        spatial_ms_feat = self.spatial_ms(ms, update_grid=update_grid)
        spectral_fuse = self.spectral_extractor(sar, ms, update_grid=update_grid)

        sar_sigma = self.sar_uncertainty_estimator(spatial_sar_feat)
        ms_sigma = self.ms_uncertainty_estimator(spatial_ms_feat)
        sar_weight = torch.exp(-sar_sigma).unsqueeze(1).unsqueeze(1)
        ms_weight = torch.exp(-ms_sigma).unsqueeze(1).unsqueeze(1)

        spatial_fuse = self.spatial_proj(sar_weight * spatial_sar_feat + ms_weight * spatial_ms_feat)
        spectral_fuse = self.spectral_proj(spectral_fuse)

        spatial_fuse = spatial_fuse.reshape(spatial_fuse.shape[0], -1, spatial_fuse.shape[-1])
        global_patch = torch.cat([spatial_fuse, spectral_fuse], dim=1)
        global_patch = self.absolute_pos_enc(global_patch)

        mamba_paths_out = self.mamba_block(global_patch)
        local_path_out = self.local_context_path(global_patch)
        all_paths_out = torch.stack([mamba_paths_out, local_path_out], dim=1)

        K_V = all_paths_out.flatten(1, 2)
        Q = global_patch

        attn_output, _ = self.multi_path_attention(Q, K_V, K_V)
        context_enhanced_feat = self.attention_norm(global_patch + attn_output)

        avg_feat = context_enhanced_feat.mean(dim=1)
        return self.classifier(avg_feat), (sar_sigma, ms_sigma)

    def regularization_loss(self, reg_activation=1.0, reg_entropy=1.0):
        return (
                self.spatial_sar.kan_align.regularization_loss(reg_activation, reg_entropy) +
                self.spatial_ms.kan_align.regularization_loss(reg_activation, reg_entropy) +
                self.spectral_extractor.kan_spectral.regularization_loss(reg_activation, reg_entropy) +
                self.sar_uncertainty_estimator.kan1.regularization_loss(reg_activation, reg_entropy) +
                self.sar_uncertainty_estimator.kan2.regularization_loss(reg_activation, reg_entropy) +
                self.ms_uncertainty_estimator.kan1.regularization_loss(reg_activation, reg_entropy) +
                self.ms_uncertainty_estimator.kan2.regularization_loss(reg_activation, reg_entropy)
        )


# 优化模块
def mixup_data(x_sar, x_ms, y, alpha=1.0, use_cuda=True):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x_sar.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)
    mixed_x_sar = lam * x_sar + (1 - lam) * x_sar[index, :]
    mixed_x_ms = lam * x_ms + (1 - lam) * x_ms[index, :]
    y_a, y_b = y, y[index]
    return mixed_x_sar, mixed_x_ms, y_a, y_b, lam


def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2


def cutmix_data(x_sar, x_ms, y, alpha=1.0, use_cuda=True):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x_sar.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    bbx1, bby1, bbx2, bby2 = rand_bbox(x_sar.size(), lam)

    x_sar[:, :, bbx1:bbx2, bby1:bby2] = x_sar[index, :, bbx1:bbx2, bby1:bby2]
    x_ms[:, :, bbx1:bbx2, bby1:bby2] = x_ms[index, :, bbx1:bbx2, bby1:bby2]

    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x_sar.size()[-1] * x_sar.size()[-2]))
    y_a, y_b = y, y[index]
    return x_sar, x_ms, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = alpha if alpha is not None else None
        if self.alpha is not None and not isinstance(self.alpha, torch.Tensor):
            self.alpha = torch.tensor(alpha)

    def forward(self, input, target):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(input, target)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[target]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# 工具函数
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_model(model_class, model_cfg, model_path, device):
    model = model_class(**model_cfg).to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"已从 {model_path} 加载模型权重。")
    else:
        print(f"警告: 模型文件 {model_path} 不存在，将使用随机初始化的权重。")
    return model


def create_dataloaders(data_dir, size, batch_size, num_workers=0):
    train_path = os.path.join(data_dir, 'training.h5')
    val_path = os.path.join(data_dir, 'validation.h5')
    test_path = os.path.join(data_dir, 'testing.h5')

    norm_mean_sen1 = [-3.59122426e-05, -7.65856128e-06, 5.93738575e-05, 2.51662315e-05, 4.42011066e-02, 2.57610271e-01,
                      7.55674337e-04, 1.35034668e-03]
    norm_std_sen1 = [0.17555201, 0.17556463, 0.45998793, 0.45598876, 2.85599092, 8.32480061, 2.44987574, 1.4647353]
    norm_mean_sen2 = [0.12375696, 0.10927746, 0.10108552, 0.11423986, 0.15926567, 0.18147236, 0.17457403, 0.19501607,
                      0.15428469, 0.10905051]
    norm_std_sen2 = [0.03958796, 0.04777826, 0.06636617, 0.06358875, 0.07744387, 0.09101635, 0.09218467, 0.10164581,
                     0.09991773, 0.08780633]
    norm_mean = norm_mean_sen1 + norm_mean_sen2
    norm_std = norm_std_sen1 + norm_std_sen2

    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=90),
        transforms.Normalize(mean=norm_mean, std=norm_std),
    ])
    val_test_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.Normalize(mean=norm_mean, std=norm_std),
    ])

    train_dataset = SO2SAT_dataset(train_path, transform=train_transform, device='cpu')
    val_dataset = SO2SAT_dataset(val_path, transform=val_test_transform, device='cpu')
    test_dataset = SO2SAT_dataset(test_path, transform=val_test_transform, device='cpu')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=True)

    return train_loader, val_loader, test_loader


def compute_test_accuracy(model, test_loader, criterion, device, log_path, t_num):
    print('\n--- 最终测试 ---')
    model.eval()
    all_preds, all_labels = [], []
    class_correct = list(0.0 for _ in range(17))
    class_total = list(0.0 for _ in range(17))
    test_loss = 0.0

    with torch.no_grad():
        for sar, ms, labels in test_loader:
            sar, ms, labels = sar.to(device), ms.to(device), labels.to(device)
            outputs, _ = model(sar, ms)
            loss = criterion(outputs, labels)
            test_loss += loss.item() * sar.size(0)

            _, predicted = torch.max(outputs, 1)
            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                if len(c.shape) == 0: c = c.unsqueeze(0)
                class_correct[label] += c[i].item()
                class_total[label] += 1

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    oa = accuracy_score(all_labels, all_preds)
    aa = np.mean([class_correct[i] / class_total[i] if class_total[i] > 0 else 0 for i in range(17)])
    kappa = cohen_kappa_score(all_labels, all_preds)
    all_labels_np, all_preds_np = np.array(all_labels), np.array(all_preds)
    bu_mask, na_mask = all_labels_np < 10, all_labels_np >= 10
    bu_acc = accuracy_score(all_labels_np[bu_mask], all_preds_np[bu_mask]) if bu_mask.sum() > 0 else 0.0
    na_acc = accuracy_score(all_labels_np[na_mask], all_preds_np[na_mask]) if na_mask.sum() > 0 else 0.0
    avg_test_loss = test_loss / len(test_loader.dataset)

    print(f'测试结果汇总:')
    print(f'测试损失: {avg_test_loss:.4f}')
    print(f'总体准确率（OA）: {oa:.4%}')
    print(f'平均准确率（AA）: {aa:.4%}')
    print(f'Kappa系数: {kappa:.4f}')
    print(f'BU类别准确率: {bu_acc:.4%}')
    print(f'NA类别准确率: {na_acc:.4%}')

    log_message = f'=== 实验: {t_num} ===\n'
    log_message += f'测试损失: {avg_test_loss:.4f}\n'
    log_message += f'测试结果 - OA: {oa:.4%}, AA: {aa:.4%}, Kappa: {kappa:.4f}, BU: {bu_acc:.4%}, NA: {na_acc:.4%}\n'
    log_message += f'模型参数量: {count_parameters(model) / 1e6:.2f}M\n'
    log_message += '=' * 50 + '\n\n'
    with open(log_path, 'a') as f:
        f.write(log_message)
    print(f'\n测试日志已保存到: {log_path}')


# --- 主训练与评估流程 ---（彻底清理AMP相关代码）
def main():
    # 1. 配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'使用设备: {device}')
    set_seed(42)

    DATA_DIR = '/root/autodl-tmp/LCZMamba-LCZ/data/SO2SAT/unzip/culture10/'
    SAVE_DIR = '/root/autodl-tmp/LCZMamba-LCZ/saved_v2_optimized/'
    SAVE_LOG_DIR = os.path.join(SAVE_DIR, 'log/')
    SAVE_WEIGHT_DIR = os.path.join(SAVE_DIR, 'weight/')
    os.makedirs(SAVE_LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_WEIGHT_DIR, exist_ok=True)

    MODEL_CFG = dict(sar_channels=8, ms_channels=10, spatial_patch_dim=64, spectral_dim=128, mamba_d_model=128,
                     mamba_layers=2, num_classes=17)
    T_NUM = "uncertainty_attention_enhanced_optimized"
    MAX_EPOCH = 200
    BATCH_SIZE = 8
    BASE_LR = 1e-3
    SIZE = 64
    LOG_INTERVAL = 10
    VAL_INTERVAL = 1
    CHECKPOINT_INTERVAL = 50
    PATIENCE = 15
    KAN_UPDATE_GRID_INTERVAL = 30
    KAN_REG_WEIGHT = 1e-5
    UNCERTAINTY_LOSS_WEIGHT = 0.01
    MIXUP_ALPHA = 0.2
    CUTMIX_ALPHA = 1.0
    MIXUP_PROB = 0.5

    # 2. 数据
    train_loader, val_loader, test_loader = create_dataloaders(DATA_DIR, SIZE, BATCH_SIZE)
    steps_per_epoch = len(train_loader)

    # 3. 模型、损失、优化器
    model = LCZMamba(**MODEL_CFG).to(device)
    criterion = nn.CrossEntropyLoss()

    def uncertainty_loss(sar_sigma, ms_sigma):
        return torch.mean(sar_sigma ** 2 + ms_sigma ** 2)

    optimizer = SAM(model.parameters(), base_optimizer=Lion, lr=BASE_LR, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=BASE_LR, epochs=MAX_EPOCH,
                                              steps_per_epoch=steps_per_epoch, pct_start=0.1,
                                              anneal_strategy='cos', cycle_momentum=False)

    early_stopping = EarlyStopping(patience=PATIENCE, verbose=True,
                                   path=os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl'))
    best_valid_acc = 0.0

    # 4. 训练循环（无任何AMP相关代码）
    for epoch in range(MAX_EPOCH):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        # KAN网格更新
        if epoch % KAN_UPDATE_GRID_INTERVAL == 0 and epoch > 0:
            print(f"Epoch {epoch}: 更新 KAN 网格...")
            train_iter = iter(train_loader)
            sar_update, ms_update, _ = next(train_iter)
            with torch.no_grad():
                model(sar_update.to(device), ms_update.to(device), update_grid=True)

        for i, (sar, ms, labels) in enumerate(train_loader):
            sar, ms, labels = sar.to(device), ms.to(device), labels.to(device)
            lam = None

            # 应用Mixup或Cutmix
            if np.random.rand() < MIXUP_PROB:
                if np.random.rand() < 0.5 and MIXUP_ALPHA > 0:
                    sar, ms, labels_a, labels_b, lam = mixup_data(sar, ms, labels, alpha=MIXUP_ALPHA)
                elif CUTMIX_ALPHA > 0:
                    sar, ms, labels_a, labels_b, lam = cutmix_data(sar, ms, labels, alpha=CUTMIX_ALPHA)

            # 前向传播（无AMP）
            outputs, (sar_sigma, ms_sigma) = model(sar, ms)
            # 计算损失
            if lam is not None:
                loss_cls = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss_cls = criterion(outputs, labels)
            loss_kan = KAN_REG_WEIGHT * model.regularization_loss()
            loss_uq = UNCERTAINTY_LOSS_WEIGHT * uncertainty_loss(sar_sigma, ms_sigma)
            total_loss = loss_cls + loss_kan + loss_uq

            # SAM第一步优化
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.first_step(zero_grad=True)

            # 第二次前向传播
            outputs2, (sar_sigma2, ms_sigma2) = model(sar, ms)
            if lam is not None:
                loss_cls2 = mixup_criterion(criterion, outputs2, labels_a, labels_b, lam)
            else:
                loss_cls2 = criterion(outputs2, labels)
            loss_kan2 = KAN_REG_WEIGHT * model.regularization_loss()
            loss_uq2 = UNCERTAINTY_LOSS_WEIGHT * uncertainty_loss(sar_sigma2, ms_sigma2)
            total_loss2 = loss_cls2 + loss_kan2 + loss_uq2

            # SAM第二步优化
            total_loss2.backward()
            optimizer.second_step(zero_grad=True)
            scheduler.step()  # 仅更新学习率，无scaler

            # 统计训练指标
            with torch.no_grad():
                running_loss += total_loss.item() * sar.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            if (i + 1) % LOG_INTERVAL == 0:
                train_acc = correct / total
                avg_loss = running_loss / (i + 1) / BATCH_SIZE
                print(f'训练: Epoch[{epoch:03d}/{MAX_EPOCH:03d}] Batch[{i + 1:03d}/{steps_per_epoch:03d}] '
                      f'总损失: {avg_loss:.4f} 准确率: {train_acc:.2%} LR: {scheduler.get_last_lr()[0]:.6f}')

        # 保存检查点（无scaler_state_dict）
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': running_loss / len(train_loader.dataset)
            }, os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_epoch_{epoch + 1}_checkpoint.pth'))

        # 验证
        if (epoch + 1) % VAL_INTERVAL == 0:
            model.eval()
            val_loss, correct_val, total_val = 0.0, 0, 0
            all_preds_val, all_labels_val = [], []

            with torch.no_grad():
                for sar, ms, labels in val_loader:
                    sar, ms, labels = sar.to(device), ms.to(device), labels.to(device)
                    outputs, (sar_sigma, ms_sigma) = model(sar, ms)
                    loss_cls = criterion(outputs, labels)
                    loss_kan = KAN_REG_WEIGHT * model.regularization_loss()
                    loss_uq = UNCERTAINTY_LOSS_WEIGHT * uncertainty_loss(sar_sigma, ms_sigma)
                    total_loss_val = loss_cls + loss_kan + loss_uq

                    val_loss += total_loss_val.item() * sar.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    total_val += labels.size(0)
                    correct_val += (predicted == labels).sum().item()
                    all_preds_val.extend(predicted.cpu().numpy())
                    all_labels_val.extend(labels.cpu().numpy())

            val_acc = correct_val / total_val
            val_loss_epoch = val_loss / len(val_loader.dataset)
            kappa = cohen_kappa_score(all_labels_val, all_preds_val)

            print(
                f'验证: Epoch[{epoch:03d}/{MAX_EPOCH:03d}] 损失: {val_loss_epoch:.4f} 准确率: {val_acc:.2%} kappa: {kappa:.4f} 最佳: {best_valid_acc:.2%}')

            if val_acc > best_valid_acc:
                best_valid_acc = val_acc
                torch.save(model.state_dict(), os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl'))
                print(f'已保存最佳模型!')

            early_stopping(val_loss_epoch, model)
            if early_stopping.early_stop:
                print(f"早停触发！验证损失连续{PATIENCE}个epoch未下降。")
                break

    # 5. 最终测试
    best_model_path = os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl')
    final_model = load_model(LCZMamba, MODEL_CFG, best_model_path, device)
    test_log_path = os.path.join(SAVE_LOG_DIR, 'test_log.txt')
    compute_test_accuracy(final_model, test_loader, criterion, device, test_log_path, T_NUM)


if __name__ == '__main__':
    main()