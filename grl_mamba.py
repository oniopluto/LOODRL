import torch
from models.Bimamba_3_3 import Mamba_PPG
from models.pseudo_domain import domain_discriminator, ReverseLayerF, set_dlabel
from utils.util import dataset
from utils.Loss import IRMLoss, known_loss, unknown_loss
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import os
import pickle

os.environ['TORCH'] = torch.__version__
print(torch.__version__)
print("CUDA available? ", torch.cuda.is_available())

dev = torch.device('cuda:0') if torch.cuda.is_available() else torch.device("cpu")
print("Device in use is ", dev)

substr_map = [
    ('Capnobase'),
    ('bidmc'),
    ('Dalia'),
    ('MIMIC'),
    ('PTT')
]

directory = os.getcwd()
read_directory_train = directory + "/./data/BIDMC/ppg_train_bidmc320.txt"
# 可替换为：
# data/Capnobase/ppg_train_Cap320.txt
# data/Dalia/ppg_train_dalia320.txt
# data/PTT/ppg_train_PTT320.txt


with open(read_directory_train, "rb") as fp:
    train_data = pickle.load(fp)

X_train = train_data
X_train = X_train.reshape(len(train_data) * len(train_data[0]), -1)
Y_train = np.zeros((len(X_train)))
n_classes = len(train_data)

for i in range(n_classes):
    for j in range(len(train_data[0])):
        Y_train[j + i * len(train_data[0])] = i
read_directory_test = directory + "/./data/BIDMC/ppg_test_bidmc320.txt"
with open(read_directory_test, "rb") as fp:
    test_data = pickle.load(fp)

X_test = test_data
X_test = X_test.reshape((len(X_test) * len(X_test[0])), -1)
Y_test = np.zeros((len(X_test)))

for i in range(len(test_data)):
    for j in range(len(test_data[0])):
        Y_test[j + i * len(test_data[0])] = i

print(np.unique(Y_train, return_counts=True))
print(np.unique(Y_test, return_counts=True))


train_set = dataset(X_train, Y_train)
test_set = dataset(X_test, Y_test)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)

N_domain = 6

model = Mamba_PPG(
    patch_size=4,
    in_chans=1,
    depths=[4, 2, 4, 2],
    dims=[16, 32, 64, 128],
    num_classes=n_classes + 1,
).to(dev)

# 两个域分类器分别用于梯度反转和伪域识别
discriminator = domain_discriminator(N=N_domain).to(dev)
dclasser = domain_discriminator(N=N_domain).to(dev)

mamba_optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
discriminator_optimizer = torch.optim.AdamW(discriminator.parameters(), lr=0.001, weight_decay=0.00001)
d_optimizer = torch.optim.AdamW(dclasser.parameters(), lr=0.001, weight_decay=0.00001)

optimizers = [mamba_optimizer, discriminator_optimizer, d_optimizer]

cls_loss = nn.CrossEntropyLoss()

training_epochs = 200
print('Learning Started!')
max_acc = 0

for epoch in range(training_epochs):
    epoch_loss = []
    train_predict = []

    model.train()

    # 分类与不变风险最小化训练
    for data in train_loader:
        inputs = data[0].float()
        labels = data[1].long().to(dev)
        domain_label = data[2].long().to(dev)
        inputs_data = inputs.unsqueeze(1).to(dev)
        pred, _, _, _ = model(inputs_data)
        pred_loss = known_loss(pred, labels) + unknown_loss(pred, labels)
        irm_loss = IRMLoss(pred, labels, domain_label)
        loss = pred_loss + irm_loss

        optimizers[0].zero_grad()
        loss.backward()
        optimizers[0].step()

        epoch_loss.append(loss.item())
        predicted_classes = torch.argmax(pred, dim=1)
        pred_result = (labels == predicted_classes).int()
        train_predict.append(pred_result)

    sum_loss = np.array(epoch_loss).sum()
    train_acc = torch.cat(train_predict, dim=0)
    model.eval()
    dclasser.eval()
    if epoch % 5 == 0:
        # 根据当前特征重新分配伪域标签
        set_dlabel(train_loader, model, dclasser, dev)

    model.train()
    discriminator.train()
    dclasser.train()

    # 梯度反转与域分类
    for data in train_loader:
        inputs = data[0].float()
        labels = data[1].long().to(dev)
        domain_label = data[2].long().to(dev)
        inputs_data = inputs.unsqueeze(1).to(dev)

        pred, inv_x, spe_x, _ = model(inputs_data)

        grl_x = ReverseLayerF.apply(inv_x, 0.1)
        grl_pred = discriminator(grl_x)
        domain_pred = dclasser(spe_x)

        pred_loss = cls_loss(pred, labels)
        grl_loss = cls_loss(grl_pred, domain_label)
        domain_loss = cls_loss(domain_pred, domain_label)
        loss = pred_loss + (domain_loss + grl_loss) * 0.5

        for opt in optimizers:
            opt.zero_grad()
        loss.backward()
        for opt in optimizers:
            opt.step()

    model.eval()
    discriminator.eval()
    dclasser.eval()

    test_predict = []
    for data in test_loader:
        inputs = data[0].float()
        labels = data[1].long().to(dev)
        inputs_data = inputs.unsqueeze(1).to(dev)

        pred, _, _, _ = model(inputs_data)
        predicted_classes = torch.argmax(pred, dim=1)
        pred_result = (labels == predicted_classes).int()
        test_predict.append(pred_result)

    test_predict = torch.cat(test_predict, dim=0)
    tr_acc = train_acc.sum() / len(train_acc)
    te_acc = test_predict.sum() / len(test_predict)
    if max_acc <= te_acc:
        max_acc = te_acc
        all_data = dict(optimizer=optimizers[0].state_dict(),
                        model=model.state_dict(),
                        epoch=epoch)
        for substr in substr_map:
            if substr in read_directory_train:
                file_name = f'./Pth_store/{substr}/mamba2_{substr}.pth'
                break
        torch.save(all_data, file_name)
    print(
        f"epoch: {epoch} loss: {sum_loss:.6f} train acc: {tr_acc.item():.6f} test acc: {te_acc.item():.6f} best_acc: {max_acc.item():.6f}")
