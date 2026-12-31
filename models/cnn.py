from torch import nn
if __package__:
    from .pooling import make_pool
else:
    from pooling import make_pool


class CNN(nn.Module):
    def __init__(self, method="max"):
        super().__init__()
        blocks = []
        cin = 3
        for cout in (32, 64, 128):
            blocks.append(nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(),
                make_pool(method, cout)))
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.blocks(x).mean(dim=(-2, -1)))
