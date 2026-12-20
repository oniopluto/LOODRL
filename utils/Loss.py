import torch
from torch import autograd
import torch.nn.functional as F

def IRMLoss(logits, label, domain):
    #Invariant Risk Minimization
    def penalty(logits, y):
        scale = torch.tensor(1.).to(logits[0].device).requires_grad_()
        loss = F.cross_entropy(logits*scale, y)
        grad = autograd.grad(loss, [scale], create_graph=True)[0]
        return torch.sum(grad**2)
    Logits, Label = [], []
    for i in torch.unique(domain).cpu().numpy().tolist():
        Logits.append(logits[domain==i])
        Label.append(label[domain==i])
    reguloss = sum([penalty(Logits[i], Label[i]) for i in range(len(Label))])
    return reguloss


def known_loss(logits, labels):
    return F.cross_entropy(logits, labels)


def unknown_loss(logits, labels):
    B, C = logits.shape
    K = C - 1

    masked_logits = []

    for i in range(B):
        y_i = labels[i]

        if y_i == 0:
            masked = logits[i, 1:]
        elif y_i == K:
            masked = logits[i, :K]
        else:
            left = logits[i, :y_i]
            right = logits[i, y_i + 1:]
            masked = torch.cat([left, right], dim=0)

        masked_logits.append(masked)

    masked_logits = torch.stack(masked_logits, dim=0)

    targets = torch.full((B,), K - 1, dtype=torch.long, device=logits.device)

    loss = F.cross_entropy(masked_logits, targets)

    return loss
