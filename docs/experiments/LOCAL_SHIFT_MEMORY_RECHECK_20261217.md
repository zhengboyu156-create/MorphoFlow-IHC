# Local shift computation recheck

The nine offsets are now evaluated separately. The objective, neighborhood,
penalty and selected minimum remain unchanged. The implementation avoids
materializing the large repeated feature and residual tensors. Autograd still
retains intermediates for the offsets, so GPU peak memory must be measured.

On one CPU thread, using 1x1x256x256 inputs and seven forward/backward
iterations after warmup, the median was approximately 68.7 ms for the prior
batched implementation and 37.7 ms for the offset loop. This is an isolated
loss measurement. GPU kernel launch overhead can change the result.

The regression test compares both outputs and gradients for predicted and
target tensors against the batched implementation, including boundaries.
The full CPU suite passed 237 tests. No GPU or end-to-end speed or quality
claim has been verified. The pilot configuration remains opt-in.
