import os.path
import json
import scipy.misc
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize

# In this exercise task you will implement an image generator. Generator objects in python are defined as having a next function.
# This next function returns the next generated object. In our case it returns the input of a neural network each time it gets called.
# This input consists of a batch of images and its corresponding labels.
class ImageGenerator:
    def __init__(self, file_path, label_path, batch_size, image_size, rotation=False, mirroring=False, shuffle=False):
        # Define all members of your generator class object as global members here.
        # These need to include:
        # the batch size
        # the image size
        # flags for different augmentations and whether the data should be shuffled for each epoch
        # Also depending on the size of your data-set you can consider loading all images into memory here already.
        # The labels are stored in json format and can be directly loaded as dictionary.
        # Note that the file names correspond to the dicts of the label dictionary.

        self.class_dict = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog',
                           7: 'horse', 8: 'ship', 9: 'truck'}
        # TODO: implement constructor
        # Save input data
        self.batch_size = batch_size
        self.image_size = image_size
        self.rotation = rotation
        self.mirroring = mirroring
        self.shuffle = shuffle
        # Load Data from JSON file
        with open(label_path, 'r') as labels:
            self.labels = json.load(labels)
        # Load images already
        self.pics = []
        for name in self.labels.keys():
            path_to_img = os.path.join(file_path, f"{name}.npy")
            img = np.load(path_to_img)
            self.pics.append(img)
        self.pics_labels = list(self.labels.values())
        # set some parameters for next() method
        self.idx = 0
        self.nr_img = len(self.labels)



    def next(self):
        # This function creates a batch of images and corresponding labels and returns them.
        # In this context a "batch" of images just means a bunch, say 10 images that are forwarded at once.
        # Note that your amount of total data might not be divisible without remainder with the batch_size.
        # Think about how to handle such cases
        # indexing
        start_idx = self.idx
        end_idx = self.idx + self.batch_size
        batch_pics = []
        batch_labels = []
        # special case (end of the data set)
        if end_idx >= self.nr_img:
            for i in range(start_idx, self.nr_img):
                pic = self.pics[i]
                label = self.pics_labels[i]
                batch_pics.append(resize(pic, self.image_size))
                batch_labels.append(label)
            end_idx = end_idx-self.nr_img
            start_idx = 0
        for i in range(start_idx, end_idx):
            pic = self.pics[i]
            label = self.pics_labels[i]
            batch_pics.append(resize(pic, self.image_size))
            batch_labels.append(label)
        # set idx for next time
        self.idx = end_idx
        return np.array(batch_pics), np.array(batch_labels)

    def augment(self,img):
        # this function takes a single image as an input and performs a random transformation
        # (mirroring and/or rotation) on it and outputs the transformed image
        #TODO: implement augmentation function

        return img

    def current_epoch(self):
        # return the current epoch number
        return 0

    def class_name(self, x):
        # This function returns the class name for a specific input
        #TODO: implement class name function
        return
    def show(self):
        # In order to verify that the generator creates batches as required, this functions calls next to get a
        # batch of images and labels and visualizes it.
        #TODO: implement show method
        pass

