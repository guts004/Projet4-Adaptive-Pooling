import torch
from torch import nn
from torch.nn import functional as F


class BlurPool(nn.Module):
    """Filtre binomial par canal. Pour Ahmed, stride=1 conserve la taille."""
    def __init__(self, stride=2):
        super().__init__()
        self.stride = stride
        k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16
        self.register_buffer("kernel", k[None, None])

    def forward(self, x):
        c = x.size(1)
        # Réflexion aux bords pour conserver les cartes constantes.
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(padded, self.kernel.to(x).expand(c, 1, 3, 3),
                        stride=self.stride, groups=c)


def haar(x):
    """Retourne [B,C,4,H/2,W/2] dans l'ordre LL, LH, HL, HH."""
    if x.size(-1) % 2 or x.size(-2) % 2:
        raise ValueError("Haar nécessite des dimensions paires.")
    a, b, c, d = F.pixel_unshuffle(x, 2).unflatten(1, (-1, 4)).unbind(2)
    return torch.stack((a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d), dim=2) / 2


def inverse_haar(bands):
    l, h, v, d = bands.unbind(2)
    pixels = torch.stack((l+h+v+d, l-h+v-d, l+h-v-d, l-h-v+d), dim=2) / 2
    return F.pixel_shuffle(pixels.flatten(1, 2), 2)


class HaarPool(nn.Module):
    def __init__(self, channels, mode="ll"):
        super().__init__()
        self.mode = mode
        if mode in ("full", "grouped"):
            groups = channels if mode == "grouped" else 1
            self.project = nn.Conv2d(4*channels, channels, 1, groups=groups)
        elif mode not in ("ll", "half"):
            raise ValueError(mode)

    def forward(self, x):
        bands = haar(x)
        if self.mode in ("ll", "half"):
            return bands[:, :, 0] / (2 if self.mode == "half" else 1)
        # Les quatre bandes de chaque canal sont contiguës.
        return self.project(bands.flatten(1, 2))


def make_pool(name, channels):
    if name == "max":
        return nn.MaxPool2d(2)
    if name == "blur":
        return BlurPool()
    if name == "max_blur":
        return nn.Sequential(nn.ReflectionPad2d((0, 1, 0, 1)),
                             nn.MaxPool2d(2, stride=1), BlurPool())
    return HaarPool(channels, name)
