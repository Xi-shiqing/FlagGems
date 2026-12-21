# BF16 operator precision on T-Head PPU

For inference integrations using FlagGems and the fused operators in
`flag_gems.fused.protenix`, enable the December 19 policy around the forward pass.

```python
import torch
import flag_gems
from flag_gems.runtime.backend._thead.protenix_precision import precision_ops

with torch.inference_mode(), flag_gems.use_gems(), precision_ops():
    output = model(inputs)
```

The scope temporarily replaces process-wide operator hooks and restores them
on exit. Use one scope at a time, without concurrent inference or nesting.
The separate T-Head BF16 SiLU rounding fix applies outside this scope too.
The compressed tables supply numerical corrections for reciprocal square root
and sigmoid. They must ship with the Python package.

Use `precision_ops(candidate=True)` to try the experimental prefix correction
and StableGuard policy. The packaged implementation still needs PPU regression
testing. Local CPU checks cover routing and hook restoration.
