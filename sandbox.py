import torch


max_insertions = 10

ex = torch.distributions.Exponential(1.0).sample((1, max_insertions))
print(ex)