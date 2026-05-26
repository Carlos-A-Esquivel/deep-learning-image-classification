import torch
from torch import nn
from config import KERNEL_SIZE, STRIDE, PADDING

class CNN(nn.Module):
    def __init__(self, in_channels, input_height, input_width, filters, num_classes):
        super(CNN, self).__init__()

        conv_blocks = []
        current_channels = in_channels

        for num_filters in filters:
            conv_blocks.append(nn.Conv2d(
                in_channels=current_channels,
                out_channels=num_filters,
                kernel_size=KERNEL_SIZE,
                stride=STRIDE,
                padding=PADDING
            ))
            conv_blocks.append(nn.BatchNorm2d(num_filters))
            conv_blocks.append(nn.ReLU())
            conv_blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
            current_channels = num_filters

        self.conv_layers = nn.Sequential(*conv_blocks)

        dummy = torch.zeros(1, in_channels, input_height, input_width)
        with torch.no_grad():
            conv_out = self.conv_layers(dummy)

        flatten_size = conv_out.numel()

        self.fc = nn.Linear(flatten_size, num_classes)

    def forward(self, x):
        x = self.conv_layers(x)

        x = x.view(x.size(0), -1)

        return self.fc(x)