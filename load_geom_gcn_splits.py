import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch

import urllib.request
import numpy as np


def load_geom_gcn_splits(data, dataset_name, splits_dir='./data/Texas/splits'):
    os.makedirs(splits_dir, exist_ok=True)
    num_splits = 10
    train_masks = torch.zeros(data.num_nodes, num_splits, dtype=torch.bool)
    val_masks = torch.zeros(data.num_nodes, num_splits, dtype=torch.bool)
    test_masks = torch.zeros(data.num_nodes, num_splits, dtype=torch.bool)

    base_url = f"https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master/splits/"
    for split in range(num_splits):
        file_name = f"{dataset_name.lower()}_split_0.6_0.2_{split}.npz"
        local_path = os.path.join(splits_dir, file_name)
        if not os.path.exists(local_path):
            url = base_url + file_name
            print(f"Downloading {file_name}...")
            urllib.request.urlretrieve(url, local_path)
        # 读取npz文件
        with np.load(local_path) as npz:
            train_masks[:, split] = torch.from_numpy(npz['train_mask']).bool()
            val_masks[:, split] = torch.from_numpy(npz['val_mask']).bool()
            test_masks[:, split] = torch.from_numpy(npz['test_mask']).bool()

    data.train_mask = train_masks
    data.val_mask = val_masks
    data.test_mask = test_masks
