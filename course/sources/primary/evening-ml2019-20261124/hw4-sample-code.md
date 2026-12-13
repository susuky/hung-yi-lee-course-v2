# 2019 Spring ML HW4 - 手把手教學 


## Saliency Map
1. import Package
```python
import sys
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
```
2. load training data
```python
x_train, x_label = ...
```
3. load your trained model from HW3
```python
model = Classifier()
model.load_state_dict(torch.load('model.pth'))
model.cuda()
```
4. Compute Saliency
```python
def compute_saliency_maps(x, y, model):
    model.eval()
    x.requires_grad_()
    y_pred = model(x.cuda())
    loss_func = torch.nn.CrossEntropyLoss()
    loss = loss_func(y_pred, y.cuda())
    loss.backward()

    saliency = x.grad.abs().squeeze().data
    return saliency
```
5. Plot saliency maps and save
```python
def show_saliency_maps(x, y, model):
    x_org = x.squeeze().numpy()
    # Compute saliency maps for images in X
    saliency = compute_saliency_maps(x, y, model)

    # Convert the saliency map from Torch Tensor to numpy array and show images
    # and saliency maps together.
    saliency = saliency.detach().cpu().numpy()
    
    num_pics = x_org.shape[0]
    for i in range(num_pics):
        # You need to save as the correct fig names
        plt.imsave('p3/pic_'+ str(i), x_org[i], cmap=plt.cm.gray)
        plt.imsave('p3/saliency_'+ str(i), saliency[i], cmap=plt.cm.jet)

# using the first ten images for example
show_saliency_maps(x_train[0:10], x_label[0:10], model)

```
6. Note
* Remember to pick **one image from each class** and plot their saliency maps. Then, save them with the correspoding name mentioned in class.

## LIME
1. Install Package
```bash
pip install lime
```
2. Write some code (づ′・ω・）づ
```python
import numpy as np
import torch
from lime import lime_image
from skimage.segmentation import slic
import matplotlib.pyplot as plt

# load data and model
x_train = torch.load('data/train_data.pth')
x_label = torch.load('data/train_label.pth')

# Lime needs RGB images
# TODO:
# x_train_rgb = ?

model = Classifier()
model.load_state_dict(torch.load('model.pth'))
model.eval().cuda()

# two functions that lime image explainer requires
def predict(input):
    # Input: image tensor
    # Returns a predict function which returns the probabilities of labels ((7,) numpy array)
    # ex: return model(data).numpy()
    # TODO:
    # return ?

def segmentation(input):
    # Input: image numpy array
    # Returns a segmentation function which returns the segmentation labels array ((48,48) numpy array)
    # ex: return skimage.segmentation.slic()
    # TODO:
    # return ?

# Initiate explainer instance
explainer = lime_image.LimeImageExplainer()

# Get the explaination of an image
explaination = explainer.explain_instance(
                            image=x_train_rgb[idx], 
                            classifier_fn=predict,
                            segmentation_fn=segmentation
                        )

# Get processed image
image, mask = explaination.get_image_and_mask(
                                label=x_label[idx],
                                positive_only=False,
                                hide_rest=False,
                                num_features=5,
                                min_weight=0.0
                            )

# save the image
plt.imsave('img', image)
```
3. Hints
* Read [official tutorials](https://github.com/marcotcr/lime/tree/master/doc/notebooks).
* Try different segmentation function/number of segments.
* Try correct/wrong labels.
* Try adjusting args. ([Reference](https://github.com/marcotcr/lime/blob/master/lime/lime_image.py))