# ML hw7 手把手教學


## Import Module
```python
# standard library
import argparse
import csv
import time
import sys
import os
# other library
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
# PyTorch library
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils import data 
```
---

## Argparse
```python
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', default=100, type=int)
    parser.add_argument('--batch', default=128, type=int)
    parser.add_argument('--lr', default=5e-4, type=float)
    parser.add_argument('--latent_dim', default=128, type=int)
    parser.add_argument('--image_dir', default='', type=str)
    parser.add_argument('--test_case', default='', type=str)
    parser.add_argument('--output_name', default='', type=str)
    parser.add_argument('--model_name', default='', type=str)
    args = parser.parse_args()
    main(args)
```
 e.g. python3 train.py  --image_dir [images directory]  --test_case [testcase] --output_name [output csv]

---
## Preprocess
``` python
class Dataset(data.Dataset):
    def __init__(self, imgae_dir):
        self.total_img = []
        for i in range(1, 40001):
            print("loading image %d/40000" % i, end='\r')
            fname = os.path.join(imgae_dir, "%06d.jpg" % (i))
            img = Image.open(fname)
            img.load()
            row = np.asarray(img)
            self.total_img.append(row)
            
        # since at pytorch conv layer, input=(N, C, H, W)
        self.total_img = np.transpose(np.array(self.total_img, dtype=float), (0, 3, 1, 2))
        # normalize
        self.total_img = (self.total_img ) / 255.0
        print("=== total image shape:",  self.total_img.shape)
        # shape = (40000, 3, 32, 32)

    def __len__(self):
        return len(self.total_img)

    def __getitem__(self, index):
        return(self.total_img[index])
```

---

## Model Construction
```python
class Net(nn.Module):
    def __init__(self, image_shape, latent_dim):
        super(Net, self).__init__()
        self.shape = image_shape
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            ....
            # TODO: define your own structure
            ....
        )
        # assume output shape is (Batch, N, 1, 1)
        
        self.fc1 = nn.Linear(N, self.latent_dim)
        self.fc2 = nn.Linear(self.latent_dim, N)

        self.decoder = nn.Sequential(
           # TODO: define yout own structure
        )

    def forward(self, x):
        x = self.encoder(x)
        # flatten
        x = x.view(len(x), -1)
        encoded = self.fc1(x)

        x = F.relu(self.fc2(encoded))
        x = x.view(-1, N, 1, 1)
        x = self.decoder(x)
        return encoded, x
```

---
## Training
```python
def training(train, val, model, device, n_epoch, batch, save_name):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('=== start training, parameter total:%d, trainable:%d' % (total, trainable))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, 
                             weight_decay=1e-5)

    for epoch in range(n_epoch):
        total_loss, best_loss = 0, 100

	# training set
        model.train()
        for idx, image in enumerate(train):
            image = image.to(device, dtype=torch.float)
            _, reconsturct = model(image)
            loss = criterion(reconsturct, image)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += (loss.item() / len(train))

            print('[Epoch %d | %d/%d] loss: %.4f' %
                 ((epoch+1), idx*batch, len(train)*batch, loss.item()), end='\r')
        print("\n  Training  | Loss:%.4f " % total_loss)

	# validation set
        model.eval()
        total_loss = 0
        with torch.no_grad():
            for idx, image in enumerate(val):
                    image = image.to(device, dtype=torch.float)
                    _, reconstruct = model(image)

                    loss = criterion(reconstruct, image)
                    total_loss += (loss.item() / len(val))
            
            print(" Validation | Loss:%.4f " % total_loss)
        # save model
        if total_loss < best_loss:
                best_loss = total_loss
                print("saving model with loss %.4f...\n" % total_loss)
                torch.save(model.state_dict(), "%s" % save_name)
```

---
## Clustering
```python
def clustering(model, device, loader, iter, reduced_dim):
    model.eval()
    latent_vec = torch.tensor([]).to(device, dtype=torch.float)
    for idx, image in enumerate(loader):
        print("predict %d / %d" % (idx, len(loader)) , end='\r')
        image = image.to(device, dtype=torch.float)
        latent, r = model(image)
        latent_vec = torch.cat((latent_vec, latent), dim=0)

    latent_vec = latent_vec.cpu().detach().numpy()
    print(latent_vec.shape)
    # shape = (40000, latent_dim)

    # tsne = TSNE(n_components=reduced_dim, verbose=1, perplexity=50, n_iter=n_iter)
    # latent_vec = tsne.fit_transform(latent_vec)

    pca = PCA(n_components=reduced_dim, copy=False, whiten=True, svd_solver='full')
    latent_vec = pca.fit_transform(latent_vec)

    kmeans = KMeans(n_clusters=2, random_state=0, max_iter=n_iter).fit(latent_vec)
    return kmeans.labels_
```
---
## Read test case
```python
def read_test_case(path):
    dm = pd.read_csv(path)
    img1 = dm['image1_name']
    img2 = dm['image2_name']
    test_case = np.transpose(np.array([img1, img2]))
    return test_case
```

---
## Output answer
```python
def prediction(label, test_case, output):
    result = []
    for i in range(len(test_case)):
        index1, index2 = int(test_case[i][0])-1, int(test_case[i][1])-1
        if label[index1] != label[index2]:
            result.append(0)
        else:
            result.append(1)
    
    result = np.array(result)
    with open(output, 'w') as f:
        f.write("id,label\n")
        for i in range(len(test_case)):
            f.write("%d,%d\n" % (i, result[i]))
```
---
## Useful Links
[1] PCA whitening: http://mccormickml.com/2014/06/03/deep-learning-tutorial-pca-and-whitening/
[2] t-SNE: https://distill.pub/2016/misread-tsne/