# Hands-On Deep Learning with oneAPI on CPUs and GPUs

**oneAPI DevSummit 2026 (UXL Foundation) · Dec 1, 2026**
Akshay Bhuvaneswari Ramakrishnan, Presidential Research Fellow, Georgia Southern University

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AkshayBRamki/Devsummit-2026-onednn/blob/main/workshop.ipynb)

See what oneAPI actually does inside an ordinary deep learning workflow, using oneDNN verbose logs, the PyTorch
profiler and compiler output, on a medical-imaging classifier (ResNet-18 on PathMNIST colon pathology).

## Before the session
1. Sign in to a Google account.
2. Click **Open in Colab** above.
3. Colab will warn that the notebook was "not authored by Google". That's standard for notebooks opened from GitHub: click **Run anyway**.
4. `Runtime → Change runtime type → CPU`.

That's it: nothing to install locally. The notebook runs on free Colab CPUs.

## What you'll do
| Module | Topic |
|---|---|
| M0 | You already use oneAPI: oneDNN inside PyTorch, and your CPU's instruction sets |
| M1 | The oneDNN switch: TensorFlow with oneDNN optimizations off and on |
| M2 | Look inside PyTorch: train, run inference, read oneDNN logs, profile |
| M3 | Fix what the log shows: `channels_last` removes layout conversions |
| M4 | bfloat16: when it helps, and why it can be 10x+ slower |
| M5 | Operator fusion and graph compilation: `torch.compile`, freezing, generated C++ |
| M6 | Beyond one CPU: a live SYCL kernel, Intel GPU (XPU) and oneCCL walkthroughs |
| Capstone | Make the pathology classifier fast without losing accuracy (post your time in the chat) |

Each module has a short **✍️ Your turn** exercise with a collapsed solution cell.

## Repository
| Path | What it is |
|---|---|
| `workshop.ipynb` | The hands-on notebook |
| `CHECKLIST.md` | Profiling checklist to use on your own models |
| `VERBOSE_CHEATSHEET.md` | How to read a oneDNN verbose line |
| `walkthroughs/xpu_same_script.py` | The same workload on an Intel GPU (`device="xpu"`) |
| `walkthroughs/ddp_xccl.py` | Distributed training with oneCCL (`backend="xccl"`), gloo fallback on CPU |
| `reference_outputs/` | A full run on free Colab (Nov 29, 2026) for comparison |

## Notes
- Free Colab CPUs vary in speed by about ±30% between runs and sessions. Compare numbers from the same cell.
- Intel GPU and multi-GPU oneCCL parts are walkthroughs because they need Intel GPU hardware.

## Data and licenses
- **PathMNIST** from MedMNIST: Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D
  biomedical image classification.* Scientific Data 10, 41 (2023). CC BY 4.0.
- Derived from **NCT-CRC-HE-100K / CRC-VAL-HE-7K**: Kather, J. N., Halama, N., & Marx, A. (2018).
  *100,000 histological images of human colorectal cancer and healthy tissue.* Zenodo. doi:10.5281/zenodo.1214456. CC BY 4.0.
- The workshop uses a random subset (2,000 training and 500 test images, 64×64), published as a release asset.
- Code in this repository: see `LICENSE`.
