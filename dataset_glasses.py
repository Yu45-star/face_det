import os
import cv2
import torch
from torch.utils.data import Dataset

class GlassesDataset(Dataset):
    def __init__(self, root, attr_file, spilt_file=None, split="train", transform=None):
        self.root = root
        self.transform = transform

        # load attribute table
        with open(attr_file, 'r') as f:
            lines = f.readlines()

        header = lines[1].split()
        eyeglasses_idx = header.index("Eyeglasses")

        # load official split
        partition = None
        if spilt_file is not None:
            partition = {}
            with open(spilt_file, 'r') as f:
                for line in f:
                    name, p = line.split()
                    partition[name] = int(p)

        self.samples = []
        
        for line in lines[2:]:
            tokens = line.split()
            img_name = tokens[0]
            label = int(tokens[eyeglasses_idx + 1])
            label = 1 if label == 1 else 0

            if partition is not None:
                p = partition[img_name]
                if (split == "train" and p != 0) or \
                    (split == "val"   and p != 1) or \
                    (split == "test"  and p != 2):
                    continue

            self.samples.append((img_name, label))

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        img_name, label = self.samples[index]
        img_path = os.path.join(self.root, img_name)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (112, 112))

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)