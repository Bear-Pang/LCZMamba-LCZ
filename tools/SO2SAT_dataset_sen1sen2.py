'''
Author: Minho Kim, Doyoung Jeong
Contact: mhk93@snu.ac.kr

Based on: https://github.com/ChunpingQiu/benchmark-on-So2SatLCZ42-dataset-a-simple-tour/blob/master/lr.py

Modified to:
1. Fix `h5py objects cannot be pickled` error.
2. Return CPU tensors to work with `pin_memory=True`.
'''
import torch
import h5py
import numpy as np
import albumentations as A
import cv2
from torch.utils.data import Dataset

class SO2SAT_dataset(Dataset):
    def __init__(self, h5path, transform, device='cuda'):
        """
        初始化数据集。
        """
        self.h5path = h5path
        self.transform = transform
        # `device` 参数在这里可以忽略，因为我们不在 Dataset 内部移动数据
        self.device = device

        # 在主进程中只获取一次数据集的长度
        with h5py.File(self.h5path, 'r') as db:
            self.max = len(db['sen1'])

    def __len__(self):
        """
        返回数据集的总样本数。
        """
        return self.max

    def __getitem__(self, index):
        """
        根据索引获取一个样本 (返回 CPU 张量)。
        """
        # 在每个子进程中独立打开文件，读取数据
        with h5py.File(self.h5path, 'r') as db:
            x1 = db['sen1'][index]
            x2 = db['sen2'][index]
            y = db['label'][index]

        # 将 numpy 数组转换为 PyTorch 张量 (在 CPU 上)
        x1 = torch.tensor(x1, dtype=torch.float32)
        x2 = torch.tensor(x2, dtype=torch.float32)

        # 按照你原有的逻辑进行拼接和变换
        concatenated_x = torch.cat((x1, x2), dim=-1).permute(2, 0, 1)

        # 应用 transform
        if self.transform:
            # 注意：Albumentations 的 transform 通常作用于 numpy 数组
            # 如果你的 transform 是为 numpy 数组设计的，需要先转换
            # 这里假设你的 transform 已经适配了 PyTorch 张量
            transformed_x = self.transform(concatenated_x)
        else:
            transformed_x = concatenated_x

        # 拆分回 sar (x1) 和 ms (x2)
        x1_transformed = transformed_x[:8, :, :]
        x2_transformed = transformed_x[8:, :, :]

        # 处理标签
        y = torch.tensor(y, dtype=torch.int64)
        y = torch.argmax(y)

        # 关键修改：不再在这里将数据移动到 GPU，直接返回 CPU 张量
        return x1_transformed, x2_transformed, y