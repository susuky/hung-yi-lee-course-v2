# 2019 Spring ML HW7 PCA - 手把手教學 


1. Import Package
```python
import os
import sys
import numpy as np 
from skimage.io import imread, imsave
```

2. Setting
```python
IMAGE_PATH = 'Aberdeen'

# Images for compression & reconstruction
test_image = ['1.jpg','10.jpg','22.jpg','37.jpg','72.jpg'] 

# Number of principal components used
k = 5
```

3. Image Processing
```python
def process(M): 
    M -= np.min(M)
    M /= np.max(M)
    M = (M * 255).astype(np.uint8)
    return M
```

4. Load Data
```python
filelist = os.listdir(IMAGE_PATH) 

# Record the shape of images
img_shape = imread(os.path.join(IMAGE_PATH,filelist[0])).shape 

img_data = []
for filename in filelist:
    tmp = imread(os.path.join(IMAGE_PATH,filename))  
    img_data.append(tmp.flatten())
```

5. Normalize & SVD
```python
training_data = np.array(img_data).astype('float32')

# Calculate mean & Normalize
mean = np.mean(training_data, axis = 0)  
training_data -= mean 

# Use SVD to find the eigenvectors 
u, s, v = np.linalg.svd('//TODO', full_matrices = False)  
```

6. Report Problem 1.c
```python
for x in test_image: 
    # Load image & Normalize
    picked_img = imread(os.path.join(IMAGE_PATH,x))  
    X = picked_img.flatten().astype('float32') 
    X -= mean
    
    # Compression
    weight = np.array(['//TODO'.dot('//TODO') for i in range(k)])  
    
    # Reconstruction
    reconstruct = process('//TODO'.dot('//TODO') + mean)
    imsave(x[:-4] + '_reconstruction.jpg', reconstruct.reshape(img_shape)) 
```

7. Report Problem 1.a
```python
average = process(mean)
imsave('average.jpg', average.reshape(img_shape))  
```

8. Report Problem 1.b
```python
for x in range(5):
    eigenface = process('//TODO')
    imsave(str(x) + '_eigenface.jpg', eigenface.reshape(img_shape))  
```

9. Report Problem 1.d
```python
for i in range(5):
    number = s[i] * 100 / sum(s)
    print(number)
```