import torch

tensor = torch.rand(3, 4)

if torch.accelerator.is_available():
    tensor = tensor.to(torch.accelerator.current_accelerator())

tensor = torch.ones(4,4)

print(f"First row: {tensor[0]}")
print(f"First column: {tensor[...,0]}")
print(f"Last column: {tensor[...,-1]}")

tensor[:,1] = 0

print(tensor)

t1 = torch.cat([tensor, tensor, tensor], dim=1)
print(t1)

y1 = tensor @ tensor.T
y2 = tensor.matmul(tensor.T)

y3 = torch.rand_like(y1)
torch.matmul(tensor, tensor.T, out=y3)

z1 = tensor * tensor
z2 = tensor.mul(tensor)

z3 = torch.rand_like(z1)
torch.mul(tensor, tensor, out=z3)

tensor.add_(5)
print(tensor)
