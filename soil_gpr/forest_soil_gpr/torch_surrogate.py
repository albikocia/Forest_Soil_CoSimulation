"""Optional PyTorch example: train a tiny surrogate for the CRIM *preview*.

This is a teaching example, not a surrogate for the gprMax FDTD solver.
No empirical field data are used; generalization claims are not justified.
"""

import argparse
from dataclasses import replace

from .model import Layer, dielectric_crim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=400)
    args = parser.parse_args()
    import torch

    torch.manual_seed(7)
    base = Layer("synthetic", 0.2, .5, .2, 1.35, 2.65, .15, .30, .10, 45)
    theta = torch.linspace(.04, .42, 180).unsqueeze(1)
    expected = torch.tensor([
        dielectric_crim(replace(base, moisture=float(x))) for x in theta.flatten()
    ], dtype=torch.float32).unsqueeze(1)
    model = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(),
                                torch.nn.Linear(32, 32), torch.nn.Tanh(),
                                torch.nn.Linear(32, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(theta), expected)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        print(f"Synthetic CRIM surrogate training MSE: {loss.item():.6f}")
        print(f"At 25% water content: predicted εr={model(torch.tensor([[.25]])).item():.2f}; "
              f"CRIM target={dielectric_crim(replace(base, moisture=.25)):.2f}")


if __name__ == "__main__":
    main()
