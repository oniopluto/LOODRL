import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Function
from scipy.spatial.distance import cdist
from collections import Counter

class domain_discriminator(nn.Module):
    def __init__(self,dim=128, dropout_rate=0.2, N = 5):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Dropout(dropout_rate),
            nn.Linear(dim, N)
        )
    def forward(self,x):
        x = x.flatten(start_dim=1)
        domain=self.classifier(x)
        return domain

class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

@torch.no_grad()
def set_dlabel(loader,model,dclassifier,device):#设置域标签
    start_test = True
    with torch.no_grad():
        iter_test = iter(loader)
        for _ in range(len(loader)):
            data = next(iter_test)
            inputs = data[0].to(device)
            inputs = inputs.unsqueeze(1).float()
            index = data[-1]
            _, _, _, inter_feat = model(inputs)
            feat2 = inter_feat[1].flatten(1)  # (B, F)
            feat4 = inter_feat[-1].flatten(1)  # (B, F)
            features = torch.cat([feat2, feat4], dim=1).unsqueeze(1)  # (B, 2F)

            feas = F.adaptive_avg_pool1d(features, 128).squeeze(1) # features
            outputs = dclassifier(feas)

            if start_test:
                all_fea = feas.float().cpu()
                all_output = outputs.float().cpu()
                all_index = index
                start_test = False
            else:
                all_fea = torch.cat((all_fea, feas.float().cpu()), 0)
                all_output = torch.cat(
                    (all_output, outputs.float().cpu()), 0)
                all_index = np.hstack((all_index, index))

    all_output = nn.Softmax(dim=1)(all_output)

    all_fea = torch.cat((all_fea, torch.ones(all_fea.size(0), 1)), 1)
    all_fea = (all_fea.t() / torch.norm(all_fea, p=2, dim=1)).t()
    all_fea = all_fea.float().cpu().numpy()

    K = all_output.size(1)

    aff = all_output.float().cpu().numpy()
    initc = aff.transpose().dot(all_fea)
    initc = initc / (1e-8 + aff.sum(axis=0)[:, None])
    dd = cdist(all_fea, initc, 'cosine')
    pred_label = dd.argmin(axis=1)

    for _ in range(1):
        aff = np.eye(K)[pred_label]
        initc = aff.transpose().dot(all_fea)
        initc = initc / (1e-8 + aff.sum(axis=0)[:, None])
        dd = cdist(all_fea, initc, 'cosine')
        pred_label = dd.argmin(axis=1)

    loader.dataset.set_labels_by_index(pred_label, all_index, 'ps_domain')
    print(Counter(pred_label))
