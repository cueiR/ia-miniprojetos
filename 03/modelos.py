from torch import nn


def mlp(camadas=(256, 128)):
    blocos = [nn.Flatten()]
    entrada = 28 * 28
    for n in camadas:
        blocos += [nn.Linear(entrada, n), nn.ReLU()]
        entrada = n
    # sem softmax aqui: a CrossEntropyLoss ja aplica
    blocos.append(nn.Linear(entrada, 10))
    return nn.Sequential(*blocos)


def lenet():
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10),
    )


def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
