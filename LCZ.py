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
from tools.early_stop import EarlyStopping
from tools.common_tools import set_seed
from tools.lion_pytorch import Lion
from torch.optim.lr_scheduler import OneCycleLR
from model.KAN import KAN, KANLinear
from tools.sam import SAM
from tools.SO2SAT_dataset_sen1sen2 import SO2SAT_dataset  # 使用已有数据集类

# --- 模型定义 ---
class SpatialGlobalFeatureExtractor(nn.Module):
    def __init__(self, in_channels, patch_dim=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, patch_dim // 3, kernel_size=1, padding=0)
        self.conv3 = nn.Conv2d(in_channels, patch_dim // 3, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(in_channels, patch_dim // 3, kernel_size=5, padding=2)
        self.bn = nn.BatchNorm2d(patch_dim)
        self.patch_conv = nn.Conv2d(patch_dim, patch_dim, kernel_size=4, stride=4)
        self.flatten = nn.Flatten(start_dim=2)
        self.kan_align = KANLinear(patch_dim, patch_dim)

    def forward(self, x, update_grid=False):
        f1, f3, f5 = self.conv1(x), self.conv3(x), self.conv5(x)
        f_multi = self.bn(torch.cat([f1, f3, f5], dim=1))
        patch = self.flatten(self.patch_conv(f_multi)).permute(0, 2, 1)
        if update_grid:
            self.kan_align.update_grid(patch)  # KAN网格更新
        return self.kan_align(patch)


class SpectralGlobalFeatureExtractor(nn.Module):
    def __init__(self, sar_channels=8, ms_channels=10, spectral_dim=64):
        super().__init__()
        self.kan_spectral = KANLinear(sar_channels + ms_channels, spectral_dim)

    def forward(self, sar, ms, update_grid=False):
        x_combined = torch.cat([sar, ms], dim=1)
        x_flatten = x_combined.flatten(start_dim=2).permute(0, 2, 1)
        if update_grid:
            self.kan_spectral.update_grid(x_flatten)  # KAN网格更新
        return self.kan_spectral(x_flatten)


# Mamba相关定义（保持不变）
try:
    from mamba_ssm import Mamba
except ImportError:
    print("警告: mamba-ssm 未安装。请运行 'pip install mamba-ssm'")

    class Mamba(nn.Module):
        def __init__(self, d_model, d_state, d_conv, expand):
            super().__init__()
            self.linear = nn.Linear(d_model, d_model)

        def forward(self, x):
            return self.linear(x)


class MultiPathMambaBlock(nn.Module):
    def __init__(self, d_model=128, n_layers=2, dropout=0.1):
        super().__init__()
        self.mamba = nn.Sequential(*[Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2) for _ in range(n_layers)])
        self.gate_proj = nn.Linear(3 * d_model, 3)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, L, D = x.shape
        path_forward, path_backward = x, x.flip(dims=[1])
        shuffle_idx = torch.randperm(L, device=x.device).unsqueeze(0).repeat(B, 1)
        path_shuffle = x.gather(dim=1, index=shuffle_idx.unsqueeze(-1).repeat(1, 1, D))

        out_forward = self.mamba(path_forward)
        out_backward = self.mamba(path_backward).flip(dims=[1])
        out_shuffle = self.mamba(path_shuffle)

        combined = torch.cat([out_forward, out_backward, out_shuffle], dim=-1)
        gate_weight = torch.softmax(self.gate_proj(combined.mean(dim=1)), dim=-1).unsqueeze(1).unsqueeze(-1)
        out = gate_weight[..., 0] * out_forward + gate_weight[..., 1] * out_backward + gate_weight[..., 2] * out_shuffle
        return self.layer_norm(out)


class LCZMamba(nn.Module):
    def __init__(self, sar_channels=8, ms_channels=10, spatial_patch_dim=64, spectral_dim=64, mamba_d_model=192,
                 mamba_layers=2, num_classes=17):
        super().__init__()
        self.spatial_sar = SpatialGlobalFeatureExtractor(in_channels=sar_channels, patch_dim=spatial_patch_dim)
        self.spatial_ms = SpatialGlobalFeatureExtractor(in_channels=ms_channels, patch_dim=spatial_patch_dim)
        self.spectral_extractor = SpectralGlobalFeatureExtractor(sar_channels, ms_channels, spectral_dim)

        self.fuse_dim = spatial_patch_dim * 2 + spectral_dim
        self.position_embed = nn.Parameter(torch.randn(1, 10000, self.fuse_dim))
        self.layer_norm = nn.LayerNorm(self.fuse_dim)

        self.mamba_block = MultiPathMambaBlock(d_model=self.fuse_dim, n_layers=mamba_layers)

        self.classifier = nn.Sequential(
            nn.Linear(self.fuse_dim, self.fuse_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.fuse_dim // 2, num_classes)
        )

    def forward(self, sar, ms, update_grid=False):
        # 前向传播时可控制是否更新KAN网格
        spatial_sar = self.spatial_sar(sar, update_grid=update_grid)
        spatial_ms = self.spatial_ms(ms, update_grid=update_grid)
        spatial_fuse = torch.cat([spatial_sar, spatial_ms], dim=-1)
        spectral_fuse = self.spectral_extractor(sar, ms, update_grid=update_grid)

        global_patch = torch.cat([spatial_fuse, spectral_fuse], dim=1)
        L = global_patch.shape[1]
        global_patch = global_patch + self.position_embed[:, :L, :]
        global_patch = self.layer_norm(global_patch)

        mamba_out = self.mamba_block(global_patch)
        avg_feat = mamba_out.mean(dim=1)
        return self.classifier(avg_feat)

    def regularization_loss(self, reg_activation=1.0, reg_entropy=1.0):
        """汇总所有KAN层的正则化损失"""
        return (self.spatial_sar.kan_align.regularization_loss(reg_activation, reg_entropy) +
                self.spatial_ms.kan_align.regularization_loss(reg_activation, reg_entropy) +
                self.spectral_extractor.kan_spectral.regularization_loss(reg_activation, reg_entropy))


# --- 主训练和评估流程 ---
def main():
    # 1. 配置参数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')
    set_seed(42)  # 设置随机种子确保可复现

    # 路径设置
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, '../../../../data/SO2SAT/unzip/culture10/')
    TRAIN_PATH = os.path.join(DATA_DIR, 'training.h5')
    VAL_PATH = os.path.join(DATA_DIR, 'validation.h5')
    TEST_PATH = os.path.join(DATA_DIR, 'testing.h5')

    SAVE_LOG_DIR = os.path.join(BASE_DIR, './saved/log/')
    SAVE_WEIGHT_DIR = os.path.join(BASE_DIR, './saved/weight/')
    os.makedirs(SAVE_LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_WEIGHT_DIR, exist_ok=True)

    # 模型与训练参数
    MODEL_CFG = dict(
        sar_channels=8, ms_channels=10,
        spatial_patch_dim=64, spectral_dim=64,
        mamba_d_model=192, mamba_layers=2,
        num_classes=17
    )
    T_NUM = "2"
    MAX_EPOCH = 200
    BATCH_SIZE = 64
    LR = 1e-3
    SIZE = 64
    LOG_INTERVAL = 10
    VAL_INTERVAL = 1
    CHECKPOINT_INTERVAL = 50
    WARMUP_EPOCHS = 1
    PATIENCE = 10
    KAN_UPDATE_GRID_INTERVAL = 20  # KAN网格更新间隔（每20个epoch）
    KAN_REG_WEIGHT = 1e-5  # KAN正则化损失权重

    # 数据归一化参数
    norm_mean_sen1 = [-3.59122426e-05, -7.65856128e-06, 5.93738575e-05, 2.51662315e-05, 4.42011066e-02, 2.57610271e-01,
                      7.55674337e-04, 1.35034668e-03]
    norm_std_sen1 = [0.17555201, 0.17556463, 0.45998793, 0.45598876, 2.85599092, 8.32480061, 2.44987574, 1.4647353]
    norm_mean_sen2 = [0.12375696, 0.10927746, 0.10108552, 0.11423986, 0.15926567, 0.18147236, 0.17457403, 0.19501607,
                      0.15428469, 0.10905051]
    norm_std_sen2 = [0.03958796, 0.04777826, 0.06636617, 0.06358875, 0.07744387, 0.09101635, 0.09218467, 0.10164581,
                     0.09991773, 0.08780633]

    # 2. 数据加载（使用已有SO2SAT_dataset类）
    train_transform = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=90),
        transforms.Normalize(mean=norm_mean_sen1 + norm_mean_sen2, std=norm_std_sen1 + norm_std_sen2),
    ])
    val_test_transform = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.Normalize(mean=norm_mean_sen1 + norm_mean_sen2, std=norm_std_sen1 + norm_std_sen2),
    ])

    # 使用工具类加载数据，已内置device处理
    train_dataset = SO2SAT_dataset(TRAIN_PATH, transform=train_transform, device=device)
    val_dataset = SO2SAT_dataset(VAL_PATH, transform=val_test_transform, device=device)
    test_dataset = SO2SAT_dataset(TEST_PATH, transform=val_test_transform, device=device)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # 3. 模型、损失函数、优化器
    model = LCZMamba(** MODEL_CFG).to(device)
    criterion = nn.CrossEntropyLoss()

    # SAM + Lion优化器
    base_optimizer = Lion
    optimizer = SAM(model.parameters(), base_optimizer=base_optimizer, lr=LR, weight_decay=5e-4)

    # 学习率调度
    pct_start = WARMUP_EPOCHS / MAX_EPOCH
    scheduler = OneCycleLR(optimizer, max_lr=LR, epochs=MAX_EPOCH, steps_per_epoch=len(train_loader),
                          pct_start=pct_start, anneal_strategy='linear')

    # 早停
    early_stopping = EarlyStopping(patience=PATIENCE, verbose=True,
                                   path=os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl'))

    # 4. 训练循环
    best_valid_acc = 0.
    best_bu_acc, best_na_acc = 0., 0.

    for epoch in range(MAX_EPOCH):
        # 训练模式
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        correct_bu, correct_na, total_bu, total_na = 0, 0, 0, 0

        # 每KAN_UPDATE_GRID_INTERVAL个epoch更新一次KAN网格
        update_grid = (epoch % KAN_UPDATE_GRID_INTERVAL == 0)

        for i, (sar, ms, labels) in enumerate(train_loader):
            # 数据已由数据集类移至device，无需再次转换

            # SAM优化器需要的closure函数
            def closure():
                optimizer.zero_grad()
                # 根据epoch决定是否更新KAN网格
                outputs = model(sar, ms, update_grid=update_grid)
                # 主损失 + KAN正则化损失
                loss = criterion(outputs, labels) + KAN_REG_WEIGHT * model.regularization_loss()
                loss.backward()
                return loss

            # SAM的两步更新
            loss = optimizer.step(closure)

            # 统计训练指标
            with torch.no_grad():
                outputs = model(sar, ms)  # 重新前向传播获取输出
                running_loss += loss.item() * sar.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                # 区分_BU和_NA类别
                bu_mask = labels < 10
                na_mask = labels >= 10
                correct_bu += (predicted[bu_mask] == labels[bu_mask]).sum().item()
                correct_na += (predicted[na_mask] == labels[na_mask]).sum().item()
                total_bu += bu_mask.sum().item()
                total_na += na_mask.sum().item()

            # 打印训练日志
            if (i + 1) % LOG_INTERVAL == 0:
                train_acc = correct / total
                bu_acc = correct_bu / total_bu if total_bu > 0 else 0.
                na_acc = correct_na / total_na if total_na > 0 else 0.
                print(
                    f'Training: Epoch[{epoch:03d}/{MAX_EPOCH:03d}] Iteration[{i + 1:03d}/{len(train_loader):03d}] '
                    f'Loss: {running_loss / (i + 1) / BATCH_SIZE:.4f} Acc:{train_acc:.2%} '
                    f'OAbu:{bu_acc:.2%} OAna:{na_acc:.2%}'
                )

        scheduler.step()  # 更新学习率

        # 间隔保存检查点
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch
            }
            torch.save(checkpoint, os.path.join(SAVE_WEIGHT_DIR, f'epoch_{epoch + 1}_checkpoint.pth'))

        # 验证
        if (epoch + 1) % VAL_INTERVAL == 0:
            model.eval()
            val_loss, correct_val, total_val = 0.0, 0, 0
            correct_bu_val, correct_na_val, total_bu_val, total_na_val = 0, 0, 0, 0
            all_preds, all_labels = [], []

            with torch.no_grad():
                for sar, ms, labels in val_loader:
                    outputs = model(sar, ms)  # 验证时不更新网格
                    loss = criterion(outputs, labels) + KAN_REG_WEIGHT * model.regularization_loss()
                    val_loss += loss.item() * sar.size(0)

                    _, predicted = torch.max(outputs.data, 1)
                    total_val += labels.size(0)
                    correct_val += (predicted == labels).sum().item()

                    # 类别统计
                    bu_mask = labels < 10
                    na_mask = labels >= 10
                    correct_bu_val += (predicted[bu_mask] == labels[bu_mask]).sum().item()
                    correct_na_val += (predicted[na_mask] == labels[na_mask]).sum().item()
                    total_bu_val += bu_mask.sum().item()
                    total_na_val += na_mask.sum().item()

                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            # 计算验证指标
            val_acc = correct_val / total_val
            val_loss_epoch = val_loss / total_val
            bu_acc_val = correct_bu_val / total_bu_val if total_bu_val > 0 else 0.
            na_acc_val = correct_na_val / total_na_val if total_na_val > 0 else 0.

            print(
                f'Valid: Epoch[{epoch:03d}/{MAX_EPOCH:03d}] Loss: {val_loss_epoch:.4f} Acc:{val_acc:.2%} '
                f'OAbu:{bu_acc_val:.2%} OAna:{na_acc_val:.2%} Best_Acc:{best_valid_acc:.2%}'
            )

            # 更新最佳模型
            if val_acc > best_valid_acc:
                best_valid_acc = val_acc
                best_bu_acc = bu_acc_val
                best_na_acc = na_acc_val
                torch.save(model.state_dict(), os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl'))

            # 早停检查
            early_stopping(val_loss_epoch, model)
            if early_stopping.early_stop:
                print("Early stopping")
                break

    # 5. 测试
    print('--- Final Testing ---')
    model.load_state_dict(torch.load(os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl')))
    model.eval()

    all_preds, all_labels = [], []
    class_correct = list(0. for _ in range(MODEL_CFG['num_classes']))
    class_total = list(0. for _ in range(MODEL_CFG['num_classes']))

    with torch.no_grad():
        for sar, ms, labels in test_loader:
            outputs = model(sar, ms)
            _, predicted = torch.max(outputs, 1)

            # 逐类统计
            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算评估指标
    oa = accuracy_score(all_labels, all_preds)
    aa = np.mean([
        class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        for i in range(MODEL_CFG['num_classes'])
    ])
    kappa = cohen_kappa_score(all_labels, all_preds)

    # 区分_BU和_NA类别
    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    bu_mask = all_labels_np < 10
    na_mask = all_labels_np >= 10
    bu_acc = accuracy_score(all_labels_np[bu_mask], all_preds_np[bu_mask]) if bu_mask.sum() > 0 else 0.
    na_acc = accuracy_score(all_labels_np[na_mask], all_preds_np[na_mask]) if na_mask.sum() > 0 else 0.

    # 打印测试结果
    print(f'Test OA: {oa:.4%}, AA: {aa:.4%}, Kappa: {kappa:.4f}')
    print(f'Test BU Acc: {bu_acc:.4%}, NA Acc: {na_acc:.4%}')
    for i in range(MODEL_CFG['num_classes']):
        if class_total[i] > 0:
            print(f'Class {i} Accuracy: {100 * class_correct[i] / class_total[i]:.2f}%')

    # 6. 保存日志
    log_message = f"Best Valid Acc: {best_valid_acc:.2%}, BU: {best_bu_acc:.2%}, NA: {best_na_acc:.2%}\n"
    log_message += f"Final Test OA: {oa:.4%}, AA: {aa:.4%}, Kappa: {kappa:.4f}, BU_Acc: {bu_acc:.4%}, NA_Acc: {na_acc:.4%}\n"
    with open(os.path.join(SAVE_LOG_DIR, 'log.txt'), 'a') as f:
        f.write(log_message)


if __name__ == '__main__':
    main()