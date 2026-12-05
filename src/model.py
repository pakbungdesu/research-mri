import torch.nn as nn
from torchvision import models


class MultiHeadResNet50(nn.Module):
    '''A multi-head ResNet-50 model for predicting ERICA_RIGHT and ERICA_LEFT scores from brain MRI images.'''
    
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # Reads the number of features coming out of ResNet-50's global average pooling layer (2048 features) 
        # right before its original classifier.
        in_features = self.backbone.fc.in_features

        # Replaces ResNet-50's original 1000-class ImageNet classification layer with a pass-through layer (Identity)
        # Outputs the raw 2048-dimensional feature vector instead of 1000 ImageNet class logits.
        self.backbone.fc = nn.Identity()

        # Creates a new fully connected linear layer (2048 -> num_classes) that predicts the ERICA_RIGHT score logits.
        self.fc_erica_r = nn.Linear(in_features, num_classes)

        # Creates a new fully connected linear layer (2048 -> num_classes) that predicts the ERICA_LEFT score logits.
        self.fc_erica_l = nn.Linear(in_features, num_classes)

    def forward(self, x):
        '''
        Defines how an input batch tensor x (shape [batch_size, 3, 224, 224]) flows through 
        the network during training and inference.

        args:
            x (torch.Tensor): A batch of brain scan images with shape [batch_size, 3, 224, 224].
        returns:
            dict: A dictionary containing two logit tensors:
                - "erica_r": Logits for ERICA_RIGHT scores with shape [batch_size, num_classes].
                - "erica_l": Logits for ERICA_LEFT scores with shape [batch_size, num_classes].
        '''

        # Passes the brain scan batch through the convolutional backbone and pooling layer, 
        # producing a feature tensor feat of shape [batch_size, 2048]
        feat = self.backbone(x)

        # Feeds feat into both classification heads in parallel and returns a dictionary containing 
        # two logit tensors ("erica_r" and "erica_l"), each of shape [batch_size, num_classes]
        return {
            "erica_r": self.fc_erica_r(feat),
            "erica_l": self.fc_erica_l(feat),
        }
    