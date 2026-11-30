# Profiling checklist (oneAPI / oneDNN on CPU and Intel GPU)

1. **Know your hardware.** `lscpu`, `torch.backends.cpu.get_cpu_capability()`. AVX2, AVX-512 and AMX decide which kernels are possible.
2. **Time honestly.** Warm up first. Report the median of several runs. Compare in the same session. Time compilation separately. On GPU, call `torch.xpu.synchronize()` before reading the clock.
3. **Look before you optimize.** Run with `ONEDNN_VERBOSE=1`: which primitives run, which kernel and instruction set, how many ms.
4. **Ask why a kernel was skipped.** `ONEDNN_VERBOSE=dispatch` prints the reasons faster implementations were rejected.
5. **Hunt reorders.** Many `reorder` lines mean layout conversions. Try `channels_last` for both model and input, then re-measure.
6. **Profile.** `torch.profiler` shows whether time is in convolutions (`aten::mkldnn_convolution` = oneDNN) or elsewhere.
7. **Precision needs hardware.** bfloat16 pays off with AVX512-BF16 or AMX (CPU) or XMX (Intel GPU). An empty oneDNN log under bf16 means a slow fallback.
8. **Compile for repeated work.** `torch.compile` (and `freezing=True` for inference). Check `TORCH_COMPILE_DEBUG=1` output to see what fused. Pay the compile cost only where the model runs many times.
9. **Check the framework's switches.** TensorFlow: `TF_ENABLE_ONEDNN_OPTS`. Each framework bundles its own oneDNN build and threading.
10. **Scale with the right backend.** `gloo` on CPU, `xccl` (oneCCL) on Intel GPUs. Verify that replicas end with identical weights.
