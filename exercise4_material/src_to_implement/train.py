import torch as t
from data import ChallengeDataset
from trainer import Trainer
from model import ResNet
from matplotlib import pyplot as plt
import numpy as np
import model
import pandas as pd
from sklearn.model_selection import train_test_split


# load the data from the csv file and perform a train-test-split
# this can be accomplished using the already imported pandas and sklearn.model_selection modules
# filename;crack;inactive
data = pd.read_csv('data.csv', sep=';')
train, val = train_test_split(data, test_size=0.1)

# set up data loading for the training and validation set each using t.utils.data.DataLoader and ChallengeDataset objects
train_dataset = ChallengeDataset(train, 'train')
val_dataset = ChallengeDataset(val, 'val')

train_dl = t.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
val_dl = t.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=True)

# create an instance of our ResNet model
model = model.ResNet()

# set up a suitable loss criterion (you can find a pre-implemented loss functions in t.nn)
# set up the optimizer (see t.optim)
# create an object of type Trainer and set its early stopping criterion

# set cuda to True if running on CIP pools or pc with nvidia gpu
trainer = Trainer(model, t.nn.BCELoss(), t.optim.Adam(model.parameters()), train_dl, val_dl, cuda=False, early_stopping_patience=5)


# go, go, go... call fit on trainer
# go, go, go... call fit on trainer
res = trainer.fit(epochs=10)

# plot the results
train_losses, val_losses = res
plt.plot(np.arange(len(train_losses)), train_losses, label='train loss')
plt.plot(np.arange(len(val_losses)), val_losses, label='val loss')
plt.yscale('log')
plt.legend()
plt.savefig('losses.png')
