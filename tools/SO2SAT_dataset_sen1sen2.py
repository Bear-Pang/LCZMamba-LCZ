'''
Author: Minho Kim, Doyoung Jeong
Contact: mhk93@snu.ac.kr

Based on: https://github.com/ChunpingQiu/benchmark-on-So2SatLCZ42-dataset-a-simple-tour/blob/master/lr.py

'''
import torch
from tensorflow.python.keras.utils.data_utils import Sequence
import h5py
import numpy as np
import albumentations as A
import cv2
from torch.utils.data import Dataset


class SO2SAT_dataset(Dataset):
    def __init__(self, h5path, transform, device='cuda'):
        # h5path=r'/media/lsy1/DATA/zyl/data/SO2SAT/unzip/blcok/training.h5'
        # h5path = r'/media/lsy1/DATA/zyl/data/Sentinel_2_48/standard_all_win48_split0.125_train.h5'
        db = h5py.File(h5path, "r")
        self.transform = transform

        self.device = device
        self.x1 = db['sen1']
        self.x2 = db['sen2']
        self.y = db['label']
        self.max = len(self.x1)

    def __len__(self):
        return self.max

    def __getitem__(self, index):
        # 对index的异常进行修正

        x1 = self.x1[index]
        x2 = self.x2[index]
        y = self.y[index]
        x1 = torch.tensor(x1, dtype=torch.float32)
        x2 = torch.tensor(x2, dtype=torch.float32)
        # Concatenate along the last dimension
        concatenated_x = torch.cat((x1, x2), dim=-1).permute(2, 0, 1).to(self.device)

        # Apply your transform (assuming self.transform is a function)
        transformed_x = self.transform(concatenated_x)
        # transformed_x = self.transform(x2)

        # Split x1 and x2 along the last dimension
        x1_transformed = transformed_x[:8, :, :]
        x2_transformed = transformed_x[8:, :, :]
        #x2_transformed = transformed_x

        y = torch.argmax(torch.tensor(y, dtype=torch.int64).to(self.device))

        return x1_transformed, x2_transformed, y
