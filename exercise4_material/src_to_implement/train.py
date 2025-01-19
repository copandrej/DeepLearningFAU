import torch as t
from data import ChallengeDataset
from trainer import Trainer
from model import ResNet
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# load the data from the csv file and perform a train-test-split
data = pd.read_csv('data.csv', sep=';')
train, val = train_test_split(data, test_size=0.1)

# set up data loading for the training and validation set each using t.utils.data.DataLoader and ChallengeDataset objects
train_dataset = ChallengeDataset(train, 'train')
val_dataset = ChallengeDataset(val, 'val')

# Hyperparameters
batch_size = 16
epochs = 35
learning_rate = 0.001

# Create an instance of our ResNet model
model = ResNet()
criterion = t.nn.BCELoss()
optimizer = t.optim.Adam(model.parameters(), lr=learning_rate)

train_dl = t.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dl = t.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=True)

# Create an object of type Trainer
trainer = Trainer(model, criterion, optimizer, train_dl, val_dl, cuda=False, early_stopping_patience=20)

# Train the model
train_losses, val_losses = trainer.fit(epochs=epochs)

# Plot the results of the best model
plt.plot(np.arange(len(train_losses)), train_losses, label='train loss')
plt.plot(np.arange(len(val_losses)), val_losses, label='val loss')
plt.yscale('log')
plt.legend()
plt.savefig('losses.png')

# Publish model on  http://lme156.informatik.uni-erlangen.de/dl-challenge/new-job