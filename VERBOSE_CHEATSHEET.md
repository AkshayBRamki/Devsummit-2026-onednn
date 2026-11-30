# Reading a oneDNN verbose line

Turn it on: `ONEDNN_VERBOSE=1` (execution timings). Other levels: `profile_create`, `dispatch`, `all`.
Set it **before** the framework starts (for example `ONEDNN_VERBOSE=1 python script.py`).

```
onednn_verbose,v1,primitive,exec,cpu,convolution,jit:avx2,forward_training,
  src:f32:a:blocked:abcd::f0 wei:f32:a:blocked:Acdb8a::f0 bia:undef::undef::: dst:f32:a:blocked:aBcd8b::f0,
  attr-scratchpad:user,alg:convolution_direct,mb32_ic3oc64_ih64oh32kh7sh2dh0ph3_iw64ow32kw7sw2dw0pw3,44.98
```

| Field | Example | Meaning |
|---|---|---|
| operation | `exec` | A primitive ran (`create` = it was built) |
| engine | `cpu` | `cpu` or `gpu` |
| primitive | `convolution` | Also `matmul`, `reorder`, `pooling`, `softmax`, `gemm_api`… |
| implementation | `jit:avx2` | Kernel family and instruction set (`brg_conv_fwd:avx2`, `…_amx`, `ref` = slow reference) |
| propagation | `forward_training` | Forward or backward pass |
| memory descriptors | `src:f32:…:abcd` | Data type and layout per tensor (`abcd` = plain NCHW; `aBcd8b` = oneDNN blocked) |
| attributes | `attr-post-ops:eltwise_relu` | Fused extra work, such as ReLU after a convolution |
| problem | `mb32_ic3oc64_ih64…` | Batch, channels, sizes, kernel, stride, padding |
| time | `44.98` | Milliseconds for this call |

**Patterns to look for**
- Many `reorder` lines → layout conversions. Try `channels_last`.
- `ref` or `gemm_api` instead of a specialised primitive → a slow or fragmented path.
- `attr-post-ops` → fusion is happening.
- No lines at all → oneDNN isn't being used (for example bf16 on a CPU without bf16 support).
