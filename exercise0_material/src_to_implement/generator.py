import math
import os.path
import json
from typing import List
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
        # Save input data
        self.batch_size = batch_size
        self.image_size = image_size
        self.rotation = rotation
        self.mirroring = mirroring
        self.shuffle = shuffle
        self.epoch_counter = 0
        self.epoch_increase = False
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

        #perform shuffling at the start
        self._shuffle_dataset()

    def _shuffle_dataset(self):
        # Shuffles the dataset, pics and pics_labels are shuffled in the same way
        if self.shuffle:
            # list of shuffled indices
            idx = np.random.permutation(self.nr_img)
            self.pics = [self.pics[i] for i in idx]
            self.pics_labels = [self.pics_labels[i] for i in idx]

    @staticmethod
    def _mirror(batch_pics: List) -> List:
        # Take a batch of images as input and performs a random mirroring on each image
        for i in range(len(batch_pics)):
            if np.random.randint(2) == 1:
                batch_pics[i] = np.flip(batch_pics[i], 1)

        return batch_pics

    @staticmethod
    def _rotate(batch_pics: List) -> List:
        # Take a batch of images as input and performs a rotation of 90 180 or 270
        for i in range(len(batch_pics)):
            # rotate by k*90 degrees tj. 90, 180 or 270, k is random integer
            batch_pics[i] = np.rot90(batch_pics[i], np.random.randint(3))

        return batch_pics

    def next(self)->(np.array, np.array(int)):
        # This function creates a batch of images and corresponding labels and returns them.
        # In this context a "batch" of images just means a bunch, say 10 images that are forwarded at once.
        # Note that your amount of total data might not be divisible without remainder with the batch_size.
        # Think about how to handle such cases
        # indexing
        start_idx = self.idx
        end_idx = self.idx + self.batch_size
        batch_pics = []
        batch_labels = []

        # Fix for the case when modulus of batch_size and number of images is 0 and epoch shouldn't be increased
        if self.epoch_increase:
            self.epoch_counter += 1
            self.epoch_increase = False

        # special case (end of the data set)
        if end_idx >= self.nr_img:
            self._shuffle_dataset()
            for i in range(start_idx, self.nr_img):
                pic = self.pics[i]
                label = self.pics_labels[i]
                batch_pics.append(resize(pic, self.image_size))
                batch_labels.append(label)
            end_idx = end_idx-self.nr_img
            start_idx = 0
            self.epoch_increase = True

        for i in range(start_idx, end_idx):
            pic = self.pics[i]
            label = self.pics_labels[i]
            batch_pics.append(resize(pic, self.image_size))
            batch_labels.append(label)
        # set idx for next time
        self.idx = end_idx

        # performs rotation and mirroring if flags are set
        if self.mirroring:
            batch_pics = self._mirror(batch_pics)

        if self.rotation:
            batch_pics = self._rotate(batch_pics)

        return np.array(batch_pics), np.array(batch_labels)

    def augment(self,img):
        # this function takes a single image as an input and performs a random transformation
        # (mirroring and/or rotation) on it and outputs the transformed image
        # This function is not tested in Unit tests

        # mirrors and/or rotates the image
        if np.random.randint(2) == 1:
            img = np.flip(img, 1)
        if np.random.randint(2) == 1:
            img = np.rot90(img, 1)

        return img

    def current_epoch(self):
        # This function returns the current epoch of the generator.
        return self.epoch_counter

    def class_name(self, int_label: int)-> str:
        # This function returns the class name for a specific input
        return self.class_dict[int_label]

    def show(self):
        # In order to verify that the generator creates batches as required, this functions calls next to get a
        # batch of images and labels and visualizes it.
        batch_pics, batch_labels = self.next()
        num_images = self.batch_size

        # Using subplots to show multiple images at once, calculating the number of rows and columns
        fig, axes = plt.subplots(4, math.ceil(num_images/4), figsize=(10, 10))
        axes = axes.flatten()

        # display all images with their corresponding labels as title
        for i, ax in enumerate(axes):
            if i < num_images:
                ax.imshow(batch_pics[i])
                # set axes title, get class name from class_name method
                ax.set_title(self.class_name(batch_labels[i]), fontsize=8)
            ax.axis('off')

        plt.tight_layout()
        plt.show()
