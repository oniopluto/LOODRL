from torch.utils.data import Dataset
import numpy as np


class dataset(Dataset):
    def __init__(self, data, label):
        super().__init__()
        self.data = data
        self.label = label
        self.ps_domain = np.zeros(len(data))

    def __getitem__(self, index):
        data = self.data[index]
        label = self.label[index]
        ps_domain = self.ps_domain[index]
        return data, label, ps_domain, index

    def set_labels_by_index(self, tlabels=None, tindex=None, label_type='ps_domain'):
        if label_type == 'ps_domain':
            self.ps_domain[tindex] = tlabels

    def __len__(self):
        return len(self.data)
