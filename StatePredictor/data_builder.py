import torch
from torch.utils.data import Dataset


class DummyDataset(Dataset):
    def __init__(self, N=10000, state_dim=3, action_dim=3):
        self.s = torch.randn(N, state_dim)
        self.a = torch.randn(N, action_dim)

        # 真实规律：s_next = s + a
        self.s_next = self.s + self.a

    def __len__(self):
        return len(self.s)

    def __getitem__(self, idx):
        return self.s[idx], self.a[idx], self.s_next[idx]


class DummyDatasetFull(Dataset):
    def __init__(self, N=10000, state_dim=3, action_dim=3):
        self.s = torch.randn(N, state_dim)
        self.a = torch.randn(N, action_dim)

        # 真实规律：next state
        self.s_next = self.s + self.a

        # 真实规律：reward
        # shape -> (N, 1)
        self.r = self.s_next.sum(dim=1, keepdim=True)

    def __len__(self):
        return len(self.s)

    def __getitem__(self, idx):
        return self.s[idx], self.a[idx], self.r[idx], self.s_next[idx]