"""Distributed data-parallel training: oneCCL (xccl) on Intel GPUs, gloo on CPU.

On a machine with 2+ Intel GPUs and PyTorch 2.8+ (XPU wheels):
    torchrun --nproc_per_node=2 ddp_xccl.py
On CPU only (any machine, including Colab), the same command falls back to gloo.
"""
import os, time, torch, torchvision, torch.distributed as dist

on_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
backend = "xccl" if on_xpu else "gloo"          # <- oneCCL does the all-reduce when this is "xccl"
dist.init_process_group(backend=backend)
rank, world = dist.get_rank(), dist.get_world_size()
local_rank = int(os.environ.get("LOCAL_RANK", 0))
device = torch.device(f"xpu:{local_rank}") if on_xpu else torch.device("cpu")
if on_xpu:
    torch.xpu.set_device(local_rank)

torch.manual_seed(rank)                         # each rank gets different data
model = torchvision.models.resnet18(num_classes=9).to(device)
model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if on_xpu else None)
opt = torch.optim.SGD(model.parameters(), lr=0.01); loss_fn = torch.nn.CrossEntropyLoss()
x = torch.randn(32, 3, 64, 64, device=device); y = torch.randint(0, 9, (32,), device=device)

for step in range(5):
    opt.zero_grad()
    loss_fn(model(x), y).backward()             # gradients are all-reduced across ranks here
    opt.step()

w = next(model.parameters()).detach().flatten()[:3].clone(); w0 = w.clone(); dist.broadcast(w0, 0)
time.sleep(rank * 0.5)
print(f"[{backend}] rank {rank}/{world} on {device}: weights identical to rank 0: {torch.allclose(w, w0)}", flush=True)
dist.destroy_process_group()
