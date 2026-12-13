# 2019 Spring ML HW8 - 手把手教學 

## I/O, Training, Testing
Please find it in [2019 Spring ML HW3 - 手把手教學 ](https://hackmd.io/s/HJNv4OwuN)

## Model
- Feature
    1. 1st layer be the ordinary convolutional layer
    2. multiple depthwise convolutional layer
    3. Pooling

- Flatten

- Classifier
A linear layer

It is better to have __less neurons in the classifier part__, since a linear layer has the most parameters.  The overall system changing is at the design of the depthwise convolutional filter size.
#### MobileNet References
- [PyTorch](https://github.com/marvis/pytorch-mobilenet/blob/master/main.py)
- [Keras](https://github.com/fchollet/deep-learning-models/blob/master/mobilenet.py)
## Training Techniques

Adding __data augmentation__ during training is better for training accuracy.

Don't forget to use __cross validation__ to find best model hyperparameters.

Both of the two techniques are essential for passing the simple baseline.

#### Augmentation Reference 
- [PyTorch](https://pytorch.org/tutorials/beginner/data_loading_tutorial.html)
- [Keras](https://keras.io/preprocessing/image/)

#### Cross validation Reference
[2019 Spring ML HW3 - 手把手教學 ](https://hackmd.io/s/HJNv4OwuN)

## How to make model size smaller
1. Use smaller filter size
2. Save/Load model __weights__ instead of saving the whole model
***Pytorch***
`torch.save(model.state_dict(), model_output_path)`
`torch.load_state_dict(torch.load(model_input_path))`
***Keras***
`model.save_weights('weightsfile.h5')`
`model.load_weights('weightsfile.h5')`

## Evaluation

#### How to get the model size
`bash test_model_size.sh model_path`

#### How to get the directory size
`du hw8 --apparent-size --bytes --max-depth=0`

Remember to measure the the directory size before you hand in your homework, since the TA evaluate the whole directory (without your report.pdf).

## Hints for the strong baseline
1. MobileNet
2. Weight Quantization

For weight quantization, the TA recommend the students simply transform the model weights from 32-bit floats into 16-bit or 8-bit for compression.  The transform function you can design by yourself or simply use python transform.

In the implementation, you can quantize the weights after training the MobileNet. Then, you need to save all the compressed weights into a dictionary.  Hence, you need to implement transform the less-bit weights to 32-bit float during the testing procedure.

You are encouraged to try out other compression techniques as well.  Please share your techniques on your report.
