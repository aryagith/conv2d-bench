# CUDA naive

First working CUDA kernel: correctness over speed. **Not implemented yet.**

Will match `cpu_baseline` semantics: single-channel, stride-1, valid
cross-correlation, float32.

When this lands, notes will cover why a naive global-memory kernel is slow
(uncoalesced loads, no reuse, occupancy) before any tiling.
