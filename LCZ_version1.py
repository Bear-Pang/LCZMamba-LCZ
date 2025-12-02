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
        self.patch_conv = nn.Conv2d(patch_dim, patch_dim, kernel_size=4, stride=4)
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

    def forward(self, sar, ms, update_grid=False):
        x_combined = torch.cat([sar, ms], dim=1)
        x_flatten = x_combined.flatten(start_dim=2).permute(0, 2, 1)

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


class LCZMamba(nn.Module):
    def __init__(self, sar_channels=8, ms_channels=10, spatial_patch_dim=64, spectral_dim=128,
                 mamba_d_model=128, mamba_layers=2, num_classes=17):
        super().__init__()
        self.spatial_sar = SpatialGlobalFeatureExtractor(in_channels=sar_channels, patch_dim=spatial_patch_dim)
        self.spatial_ms = SpatialGlobalFeatureExtractor(in_channels=ms_channels, patch_dim=spatial_patch_dim)
        self.spectral_extractor = SpectralGlobalFeatureExtractor(sar_channels, ms_channels, spectral_dim)

        self.fuse_dim = 128
        self.position_embed = nn.Parameter(torch.randn(1, 10000, 128))

        self.layer_norm = nn.LayerNorm(self.fuse_dim)
        self.mamba_block = MultiPathMambaBlock(d_model=self.fuse_dim, n_layers=mamba_layers)
        self.classifier = nn.Sequential(
            nn.Linear(self.fuse_dim, self.fuse_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.fuse_dim // 2, num_classes)
        )

    def forward(self, sar, ms, update_grid=False):
        spatial_sar_feat = self.spatial_sar(sar, update_grid=update_grid)
        spatial_ms_feat = self.spatial_ms(ms, update_grid=update_grid)
        spatial_fuse = torch.cat([spatial_sar_feat, spatial_ms_feat], dim=-1)

        spectral_fuse = self.spectral_extractor(sar, ms, update_grid=update_grid)

        global_patch = torch.cat([spatial_fuse, spectral_fuse], dim=1)

        L = global_patch.shape[1]
        global_patch = global_patch + self.position_embed[:, :L, :]
        global_patch = self.layer_norm(global_patch)

        mamba_out = self.mamba_block(global_patch)

        avg_feat = mamba_out.mean(dim=1)
        return self.classifier(avg_feat)

    def regularization_loss(self, reg_activation=1.0, reg_entropy=1.0):
        return (
                self.spatial_sar.kan_align.regularization_loss(reg_activation, reg_entropy) +
                self.spatial_ms.kan_align.regularization_loss(reg_activation, reg_entropy) +
                self.spectral_extractor.kan_spectral.regularization_loss(reg_activation, reg_entropy)
        )


# --- 主训练与评估流程 ---
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'使用设备: {device}')
    set_seed(42)

    # 数据路径
    DATA_DIR = '/root/autodl-tmp/LCZMamba-LCZ/data/SO2SAT/unzip/culture10/'
    TRAIN_PATH = os.path.join(DATA_DIR, 'training.h5')
    VAL_PATH = os.path.join(DATA_DIR, 'validation.h5')
    TEST_PATH = os.path.join(DATA_DIR, 'testing.h5')

    # 保存路径
    SAVE_DIR = '/root/autodl-tmp/LCZMamba-LCZ/saved/'
    SAVE_LOG_DIR = os.path.join(SAVE_DIR, 'log/')
    SAVE_WEIGHT_DIR = os.path.join(SAVE_DIR, 'weight/')
    os.makedirs(SAVE_LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_WEIGHT_DIR, exist_ok=True)

    # 模型与训练参数
    MODEL_CFG = dict(
        sar_channels=8, ms_channels=10, spatial_patch_dim=64,
        spectral_dim=128, mamba_d_model=128, mamba_layers=2, num_classes=17
    )
    T_NUM = "final_working_version_no_scheduler"
    MAX_EPOCH = 200
    BATCH_SIZE = 32
    LR = 1e-3  # 固定学习率
    SIZE = 64
    LOG_INTERVAL = 10
    VAL_INTERVAL = 1
    CHECKPOINT_INTERVAL = 50
    PATIENCE = 10
    KAN_UPDATE_GRID_INTERVAL = 20
    KAN_REG_WEIGHT = 1e-5

    # 数据归一化
    norm_mean_sen1 = [-3.59122426e-05, -7.65856128e-06, 5.93738575e-05, 2.51662315e-05, 4.42011066e-02, 2.57610271e-01,
                      7.55674337e-04, 1.35034668e-03]
    norm_std_sen1 = [0.17555201, 0.17556463, 0.45998793, 0.45598876, 2.85599092, 8.32480061, 2.44987574, 1.4647353]
    norm_mean_sen2 = [0.12375696, 0.10927746, 0.10108552, 0.11423986, 0.15926567, 0.18147236, 0.17457403, 0.19501607,
                      0.15428469, 0.10905051]
    norm_std_sen2 = [0.03958796, 0.04777826, 0.06636617, 0.06358875, 0.07744387, 0.09101635, 0.09218467, 0.10164581,
                     0.09991773, 0.08780633]

    # 数据变换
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

    # 数据集与DataLoader
    train_dataset = SO2SAT_dataset(TRAIN_PATH, transform=train_transform, device='cpu')
    val_dataset = SO2SAT_dataset(VAL_PATH, transform=val_test_transform, device='cpu')
    test_dataset = SO2SAT_dataset(TEST_PATH, transform=val_test_transform, device='cpu')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 模型、损失函数、优化器
    model = LCZMamba(**MODEL_CFG).to(device)
    criterion = nn.CrossEntropyLoss()

    # 使用SAM优化器（基础优化器为Lion）
    optimizer = SAM(
        model.parameters(),
        base_optimizer=Lion,
        lr=LR,
        weight_decay=5e-4
    )

    # 早停机制
    early_stopping = EarlyStopping(
        patience=PATIENCE,
        verbose=True,
        path=os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl')
    )

    best_valid_acc = 0.0
    best_bu_acc, best_na_acc = 0.0, 0.0

    # 训练循环
    for epoch in range(MAX_EPOCH):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        correct_bu, correct_na, total_bu, total_na = 0, 0, 0, 0

        # --- KAN 网格更新 ---
        # 在epoch开始时，如果需要更新，则用第一个batch的数据进行更新
        need_update_grid = (epoch % KAN_UPDATE_GRID_INTERVAL == 0)
        if need_update_grid:
            print(f"Epoch {epoch}: 更新 KAN 网格...")
            # 使用一个迭代器来获取第一个batch，这样不会打乱主循环
            train_iter = iter(train_loader)
            sar_update, ms_update, labels_update = next(train_iter)
            sar_update, ms_update = sar_update.to(device), ms_update.to(device)

            with torch.no_grad():  # 这个操作不计算梯度
                model(sar_update, ms_update, update_grid=True)
            print("KAN 网格更新完成。")

        # --- 训练 batch 循环 ---
        for i, (sar, ms, labels) in enumerate(train_loader):
            sar, ms, labels = sar.to(device), ms.to(device), labels.to(device)

            # --- SAM 优化步骤 (手动实现) ---
            # 1. First Step
            optimizer.zero_grad()
            outputs = model(sar, ms, update_grid=False)  # update_grid 始终为 False
            loss = criterion(outputs, labels) + KAN_REG_WEIGHT * model.regularization_loss()
            loss.backward()
            optimizer.first_step(zero_grad=True)

            # 2. Second Step
            outputs2 = model(sar, ms, update_grid=False)  # update_grid 始终为 False
            loss2 = criterion(outputs2, labels) + KAN_REG_WEIGHT * model.regularization_loss()
            loss2.backward()
            optimizer.second_step(zero_grad=True)

            # --- 统计训练指标 ---
            with torch.no_grad():
                # 我们可以使用第一次的outputs来计算准确率
                running_loss += loss.item() * sar.size(0)
                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                bu_mask = labels < 10
                na_mask = labels >= 10
                correct_bu += (predicted[bu_mask] == labels[bu_mask]).sum().item()
                correct_na += (predicted[na_mask] == labels[na_mask]).sum().item()
                total_bu += bu_mask.sum().item()
                total_na += na_mask.sum().item()

            # 打印训练日志
            if (i + 1) % LOG_INTERVAL == 0:
                train_acc = correct / total
                bu_acc = correct_bu / total_bu if total_bu > 0 else 0.0
                na_acc = correct_na / total_na if total_na > 0 else 0.0
                print(
                    f'训练: Epoch[{epoch:03d}/{MAX_EPOCH:03d}] Batch[{i + 1:03d}/{len(train_loader):03d}] '
                    f'损失: {running_loss / (i + 1) / BATCH_SIZE:.4f} 准确率: {train_acc:.2%} '
                    f'BU准确率: {bu_acc:.2%} NA准确率: {na_acc:.2%}'
                )

        # 保存检查点
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': running_loss / len(train_loader),
            }, os.path.join(SAVE_WEIGHT_DIR, f'epoch_{epoch + 1}_checkpoint.pth'))
            print(f'已保存检查点到: epoch_{epoch + 1}_checkpoint.pth')

        # 验证
        if (epoch + 1) % VAL_INTERVAL == 0:
            model.eval()
            val_loss, correct_val, total_val = 0.0, 0, 0
            correct_bu_val, correct_na_val, total_bu_val, total_na_val = 0, 0, 0, 0
            all_preds, all_labels = [], []

            with torch.no_grad():
                for sar, ms, labels in val_loader:
                    sar, ms, labels = sar.to(device), ms.to(device), labels.to(device)
                    outputs = model(sar, ms, update_grid=False)
                    loss = criterion(outputs, labels) + KAN_REG_WEIGHT * model.regularization_loss()
                    val_loss += loss.item() * sar.size(0)

                    _, predicted = torch.max(outputs.data, 1)
                    total_val += labels.size(0)
                    correct_val += (predicted == labels).sum().item()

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
            bu_acc_val = correct_bu_val / total_bu_val if total_bu_val > 0 else 0.0
            na_acc_val = correct_na_val / total_na_val if total_na_val > 0 else 0.0
            kappa = cohen_kappa_score(all_labels, all_preds)

            print(
                f'验证: Epoch[{epoch:03d}/{MAX_EPOCH:03d}] '
                f'损失: {val_loss_epoch:.4f} 准确率: {val_acc:.2%} kappa: {kappa:.4f} '
                f'BU准确率: {bu_acc_val:.2%} NA准确率: {na_acc_val:.2%} '
                f'最佳准确率: {best_valid_acc:.2%}'
            )

            # 更新最佳模型和早停
            if val_acc > best_valid_acc:
                best_valid_acc = val_acc
                best_bu_acc = bu_acc_val
                best_na_acc = na_acc_val
                torch.save(model.state_dict(), os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl'))
                print(f'已保存最佳模型到: {T_NUM}_best_weight.pkl')

            early_stopping(val_loss_epoch, model)
            if early_stopping.early_stop:
                print(f"早停触发！验证损失连续{PATIENCE}个epoch未下降。")
                break

    # 最终测试
    print('\n--- 最终测试 ---')
    best_model_path = os.path.join(SAVE_WEIGHT_DIR, f'{T_NUM}_best_weight.pkl')
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
    else:
        print(f"警告: 最佳模型文件 {best_model_path} 未找到，将使用最后一个epoch的模型进行测试。")

    model.eval()

    all_preds, all_labels = [], []
    class_correct = list(0.0 for _ in range(MODEL_CFG['num_classes']))
    class_total = list(0.0 for _ in range(MODEL_CFG['num_classes']))

    with torch.no_grad():
        for sar, ms, labels in test_loader:
            sar, ms, labels = sar.to(device), ms.to(device), labels.to(device)
            outputs = model(sar, ms, update_grid=False)
            _, predicted = torch.max(outputs, 1)

            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算测试指标
    oa = accuracy_score(all_labels, all_preds)
    aa = np.mean(
        [class_correct[i] / class_total[i] if class_total[i] > 0 else 0 for i in range(MODEL_CFG['num_classes'])])
    kappa = cohen_kappa_score(all_labels, all_preds)
    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    bu_mask = all_labels_np < 10
    na_mask = all_labels_np >= 10
    bu_acc = accuracy_score(all_labels_np[bu_mask], all_preds_np[bu_mask]) if bu_mask.sum() > 0 else 0.0
    na_acc = accuracy_score(all_labels_np[na_mask], all_preds_np[na_mask]) if na_mask.sum() > 0 else 0.0

    print(f'测试结果:')
    print(f'总体准确率（OA）: {oa:.4%}')
    print(f'平均准确率（AA）: {aa:.4%}')
    print(f'Kappa系数: {kappa:.4f}')
    print(f'BU类别准确率: {bu_acc:.4%}')
    print(f'NA类别准确率: {na_acc:.4%}')
    print('\n每类准确率:')
    for i in range(MODEL_CFG['num_classes']):
        if class_total[i] > 0:
            print(f'类别 {i}: {100 * class_correct[i] / class_total[i]:.2f}%')

    # 保存测试日志
    log_message = f'实验编号: {T_NUM}\n'
    log_message += f'最佳验证准确率: {best_valid_acc:.2%} (BU: {best_bu_acc:.2%}, NA: {best_na_acc:.2%})\n'
    log_message += f'测试结果 - OA: {oa:.4%}, AA: {aa:.4%}, Kappa: {kappa:.4f}, BU: {bu_acc:.4%}, NA: {na_acc:.4%}\n'
    log_message += '=' * 50 + '\n'
    with open(os.path.join(SAVE_LOG_DIR, 'test_log.txt'), 'a') as f:
        f.write(log_message)
    print(f'\n测试日志已保存到: {os.path.join(SAVE_LOG_DIR, "test_log.txt")}')


if __name__ == '__main__':
    main()