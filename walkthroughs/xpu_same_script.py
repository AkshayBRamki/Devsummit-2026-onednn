"""The workshop's PyTorch workload on an Intel GPU (XPU), with CPU fallback.

Run on a machine with an Intel GPU (Arc, Core Ultra with Arc graphics, or Data Center GPU Max) and
PyTorch from the XPU wheels:
    pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
Then:
    python xpu_same_script.py                 # fp32
    python xpu_same_script.py --bf16          # bfloat16 on the GPU's XMX engines
    python xpu_same_script.py --compile       # torch.compile on XPU
    ONEDNN_VERBOSE=1 python xpu_same_script.py --steps 1   # log lines say "gpu" instead of "cpu"
Everything below is identical to the Colab notebook except the device string.
"""
import argparse, statistics, time
import torch, torchvision

p = argparse.ArgumentParser()
p.add_argument("--bf16", action="store_true"); p.add_argument("--compile", action="store_true")
p.add_argument("--steps", type=int, default=10); p.add_argument("--batch", type=int, default=32)
a = p.parse_args()

device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"   # <- the only change
print("device:", device, "|", torch.xpu.get_device_name(0) if device == "xpu" else "CPU (no Intel GPU found)")

def sync():
    if device == "xpu":
        torch.xpu.synchronize()      # GPU work is asynchronous: wait before reading the clock

model = torchvision.models.resnet18(num_classes=9).to(device).eval()
x = torch.randn(a.batch, 3, 64, 64, device=device)
if device == "cpu":
    model = model.to(memory_format=torch.channels_last); x = x.to(memory_format=torch.channels_last)
if a.compile:
    model = torch.compile(model)

def step():
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=a.bf16):
        model(x)

t = time.perf_counter(); step(); sync(); print(f"first call: {(time.perf_counter() - t) * 1000:.0f} ms")
step(); sync()
times = []
for _ in range(a.steps):
    t = time.perf_counter(); step(); sync(); times.append((time.perf_counter() - t) * 1000)
print(f"median: {statistics.median(times):.1f} ms/step  (bf16={a.bf16}, compile={a.compile})")
