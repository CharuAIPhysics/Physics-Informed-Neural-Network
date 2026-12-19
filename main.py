import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# Exact Physics Solution
def exact_solution(t):
    return np.exp(-t) * (
        np.cos(5*t) + 0.2*np.sin(5*t)
    )

# Neural Network
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, t):
        return self.net(t)

model = PINN()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

t_physics = torch.linspace(
    0, 3, 300
).view(-1, 1).requires_grad_(True)

t_initial = torch.tensor(
    [[0.0]], requires_grad=True
)

# Training
for epoch in range(4000):
    optimizer.zero_grad()

    x0 = model(t_initial)

    dx0 = torch.autograd.grad(
        x0, t_initial, create_graph=True
    )[0]

    loss_ic = (
        (x0 - 1)**2 + dx0**2
    ).mean()

    x = model(t_physics)

    dx = torch.autograd.grad(
        x, t_physics,
        torch.ones_like(x),
        create_graph=True
    )[0]

    d2x = torch.autograd.grad(
        dx, t_physics,
        torch.ones_like(dx),
        create_graph=True
    )[0]

    residual = d2x + 2*dx + 26*x

    loss_physics = torch.mean(residual**2)

    loss = loss_ic + loss_physics

    loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        print(epoch, loss.item())

# Prediction
t_test = torch.linspace(0, 3, 200).view(-1, 1)

with torch.no_grad():
    prediction = model(t_test).numpy()

t_np = t_test.numpy()
exact = exact_solution(t_np)

error = np.mean((prediction - exact)**2)
print("Mean Squared Error:", error)

# Graph
plt.figure(figsize=(8, 4))
plt.plot(t_np, exact, label="Exact Solution")
plt.plot(t_np, prediction, "--", label="PINN Prediction")
plt.xlabel("Time")
plt.ylabel("Displacement")
plt.title("Physics Informed Neural Network")
plt.legend()
plt.grid()
plt.savefig("results.png")
plt.show()
