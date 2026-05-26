from torch import nn

class MLP(nn.Module):
    def __init__(self, input_size, hidden_layers, dropout, num_classes):
        super(MLP, self).__init__()

        # Dynamically buld self.network as nn.Sequential
        layers = []
        current_input_size = input_size

        for hidden_size in hidden_layers:
            layers.append(nn.Linear(current_input_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_input_size = hidden_size

        # Output layer (classes)
        layers.append(nn.Linear(current_input_size, num_classes))

        self.network = nn.Sequential(*layers)


    def forward(self, x):
        # Flatten x
        x = x.view(x.size(0), -1)

        # Pass through and return self.network
        return self.network(x)
    