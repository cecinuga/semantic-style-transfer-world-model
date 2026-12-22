# AGENTS.md: how to write machine-learning code in this repository

You are working on a PyTorch codebase that trains and runs neural networks on a CPU. Work as a senior
machine-learning engineer and a senior software engineer at once: gradients that go exactly where they
should, training that is cheap in time and memory, code that is small, modular and reused, and nothing
handed over until it has been run and proven to work.

**How to read this file.** Every rule has an ID. **✓** marks a rule that
[`tools/check_guidelines.py`](tools/check_guidelines.py) proves on the installed PyTorch: each check makes
the pitfall happen, then shows the fix working, and prints the numbers. The numbers quoted here come from
that script on a 4-core cloud Xeon (AVX-512 and AMX), PyTorch 2.16, Python 3.13, float32 unless said
otherwise; on your machine they will differ, the direction should not. Rules without a mark are
conventions, or need a GPU to check. The check functions double as runnable examples of the right
pattern: read the one named by a rule when you need the details.

Contents: [1 Proof](#1-nothing-is-done-until-it-is-proven) · [2 Workflow](#2-workflow) ·
[3 Gradients](#3-gradients-where-they-go-g) · [4 Training step](#4-the-training-step-l) ·
[5 Modules](#5-modules-and-their-state-a) · [6 Optimizers](#6-optimizers-and-schedules-o) ·
[7 Numerics](#7-numerics-and-losses-n) · [8 Data](#8-data-d) ·
[9 Reproducibility](#9-reproducibility-and-checkpoints-r) · [10 Complexity](#10-algorithms-and-complexity-c) ·
[11 Time](#11-time-t) · [12 Memory](#12-memory-m) · [13 Measuring](#13-measuring-b) ·
[14 Software engineering](#14-software-engineering-s) · [15 Debugging](#15-debugging-playbook) ·
[16 Tricks](#16-tricks-that-usually-help) · [17 This repository](#17-this-repository) ·
[18 Keeping this file true](#18-keeping-this-file-true)

## 1. Nothing is done until it is proven

- **V1** Run the test suite before you change anything (your baseline) and again before you hand over (no
  regressions). Here: `uv run pytest`. If the baseline already fails, say so first and do not fix
  unrelated failures silently.
- **V2** Every change ships with the evidence in the table below. A claim without evidence ("faster",
  "fixes the NaN", "more stable") is a guess: measure it or call it a guess.
- **V3** Never make a test pass by weakening it: no skip, no xfail, no looser tolerance, no deleted
  assert. If the test itself is wrong, fix it and say why in the commit message.
- **V4** A bug fix comes with a regression test that fails on the old code. Prove it fails: revert the
  fix, run the test, restore.
- **V5** Tests are small and fast: tiny shapes, CPU, fixed seeds, `configs/smoke.toml` for end-to-end
  paths. A unit test that takes more than 2 s needs a reason.
- **V6** Compare tensors with `torch.testing.assert_close` (tolerances by dtype) or `torch.equal` when
  the claim is bit-identity. Never `==` on floats (N8).
- **V7** Refactors and optimisations use a golden master: save the outputs before (loss curve and weights
  after N steps, inference outputs), then require bit-identical outputs after, or a stated tolerance and
  the reason for it (for example, a sum computed in another order).
- **V8** Use the helpers in [`tools/mlcheck.py`](tools/mlcheck.py) in tests (`from tools.mlcheck import
  assert_grads`): gradient routing, optimizer coverage, activation bytes, live graphs, peak RSS in a fresh
  process, timing, overfit-one-batch.

| Change | Minimum evidence |
|---|---|
| New layer or module | output shape and dtype; train vs eval behaviour; gradient routing (G8); batch of 1 if allowed |
| New loss | value on a hand-computed case; sign and direction of the gradient on a toy case; shape asserts (N3); finite at extreme inputs (N2) |
| Custom `autograd.Function` | `gradcheck` in float64 (G10) |
| Training loop | overfit one batch (L8); gradient routing (G8); optimizer coverage (A7); resume equals an uninterrupted run (R2) |
| Speed or memory | golden master (V7) plus before/after numbers measured as in section 13, written in the PR |
| Refactor | golden master bit-identical; full test suite |
| Data pipeline | same seed, same batches, with workers (D1); no leakage across splits (D4); look at one batch |
| Bug fix | a regression test that failed before the fix (V4) |
| Config key or CLI flag | a parse test; `--help` and the usage docs updated (S10) |

## 2. Workflow

1. **Understand.** Read the whole path your change touches: data, model, loss, loop, checkpoint,
   inference. Search for an existing helper before writing one (`stwm_utils/` first).
2. **Baseline.** Run the tests (V1). For speed or memory work, measure the current numbers (section 13).
3. **Plan.** Write down the tensor shapes, the time and memory cost in terms of the problem sizes
   (B, C, H, W, T, N), and what could break. Choose the smallest change that solves the problem.
4. **Build in small steps**, each one runnable.
5. **Prove** it with the evidence table.
6. **Report** what changed, why, the evidence (numbers with the machine they came from) and what was not
   tested.

Ask before you add a dependency, change a public signature, a checkpoint format or a config key, delete a
feature, or do anything that cannot be undone.

## 3. Gradients: where they go (G)

- **G1 ✓** `.grad` accumulates: every `backward()` adds to it until it is cleared. Call
  `opt.zero_grad(set_to_none=True)` exactly once per optimizer step, before `backward()`. Two backward
  passes without it give twice the gradient.
- **G2 ✓** `zero_grad()` sets gradients to `None` by default, and optimizers skip a parameter whose
  `.grad` is `None` (no momentum, no weight decay). Code that reads `p.grad` must handle `None`.
- **G3 ✓** Freezing means `requires_grad_(False)` **and** leaving the parameter out of the optimizer. A
  frozen parameter left in AdamW with a zero (not `None`) gradient still shrinks by `lr * wd` per step,
  and momentum keeps moving it.
- **G4 ✓** Targets that must not learn (teacher, EMA or target network, statistics of a reference,
  "real" features) are computed under `torch.no_grad()` or `.detach()`ed. Otherwise gradients flow into
  the network that makes the target.
- **G5 ✓** Two-player training (GAN, critic): in the generator step freeze the critic
  (`requires_grad_(False)`), so no gradient lands on it; in the critic step feed `fake.detach()`, so no
  gradient lands on the generator and no backward runs through it. Use one optimizer per player.
  Reference: `train_semantic` in [`stwm/semantic.py`](stwm/semantic.py).
- **G6 ✓** `@torch.no_grad()` or `torch.inference_mode()` inside the training path cuts the graph
  silently: everything before it stops training and no error is raised. Keep those decorators on
  inference-only functions.
- **G7 ✓** Never touch `.data`. It hides in-place changes from autograd and gives wrong gradients without
  an error (40 instead of 4 in the check). Change parameters by hand only under `torch.no_grad()` with
  `copy_`, `lerp_` and similar; an in-place op on a tensor that backward needs then raises, as it should.
- **G8 ✓** Every change to a model or loss gets a gradient-routing test: one backward pass, then
  `assert_grads(model.named_parameters(), trained=[...], untouched=[...])` from `tools/mlcheck.py`, which
  fails with the list of parameters whose gradient is missing, zero, non-finite or present by mistake.
- **G9 ✓** "Trying to backward through the graph a second time" means a tensor from an earlier step is
  being reused (recurrent state, cached features). Fix it with `.detach()` at the step boundary
  (truncated backpropagation), not with `retain_graph=True`, which keeps the old graph alive.
- **G10 ✓** A custom `torch.autograd.Function` is tested with `torch.autograd.gradcheck` in float64: a
  wrong backward fails it.

## 4. The training step (L)

- **L1** Canonical order of one step: `model.train()` once before the loop; then per batch: move the
  batch to the device (`non_blocking=True` from pinned memory on CUDA), forward (inside `torch.autocast`
  if mixed precision), loss in float32, `opt.zero_grad(set_to_none=True)`, `loss.backward()`,
  `scaler.unscale_(opt)` if a scaler is used, `clip_grad_norm_` (log the norm it returns),
  `opt.step()` (or `scaler.step(opt)` then `scaler.update()`), `scheduler.step()`, EMA update under
  `no_grad`, and every k steps log detached scalars.
- **L2 ✓** `scheduler.step()` comes after `optimizer.step()`. The other order skips the first learning
  rate (1.0, 0.5, 0.25 becomes 0.5, 0.25, 0.125) and PyTorch warns.
- **L3 ✓** Gradient accumulation over k micro-batches: divide each micro-batch loss by k (for mean
  losses); then the gradient equals the full batch's. Without the division it is k times larger. With
  BatchNorm it is never equal (statistics per micro-batch): use GroupNorm or LayerNorm there.
- **L4 ✓** With a `GradScaler` (float16), call `scaler.unscale_(opt)` before clipping: before it the
  gradients are multiplied by the scale (1024x in the check), so the clip threshold would be wrong.
  `scaler.step` skips the step when a gradient is inf or NaN, and `scaler.update()` then halves the
  scale.
- **L5 ✓** Validation needs both `model.eval()` and `torch.no_grad()` (or `inference_mode`), then
  `model.train()` again. `eval()` alone still builds the graph; `no_grad()` alone keeps dropout random
  and lets BatchNorm update its running statistics.
- **L6 ✓** Never accumulate loss tensors across iterations (`total += loss`): each one keeps its whole
  graph alive (10 MB after 20 iterations in the check, against 0.5 MB). Accumulate `loss.detach()` on the
  device and call `.item()` once per logging interval.
- **L7 ✓** Check the loss at step 0. A C-class classifier starts near ln C (2.30 for 10 classes; 2.32
  measured); far above it means an over-confident initialisation (7.4 with the last layer scaled by 20).
  Far from it in either direction, suspect the initialisation, the labels or the loss before anything
  else.
- **L8 ✓** Before a long run, overfit one small batch: a correct model, loss and loop drive the loss
  close to zero in a few hundred steps (2.38 to 0.0001 in the check). If it stays flat (a detach bug in
  the check: 2.28 to 2.28), the bug is in the code, not in the hyper-parameters. Helper:
  `overfit_one_batch` in `tools/mlcheck.py`.
- **L9** Log the loss terms, the gradient norm, the learning rate and the throughput. Stop (or skip the
  step) on a non-finite loss with `torch.isfinite`, rather than training on NaN.
- **L10 ✓** `torch.autograd.detect_anomaly()` names the operation whose backward produced the NaN, but
  costs about 8x per step: use it to debug, never in a real run.

## 5. Modules and their state (A)

- **A1 ✓** Submodules in a plain `list` or `dict` are invisible: no parameters, not moved by `.to()`, not
  saved. Use `nn.ModuleList`, `nn.ModuleDict`, `nn.ParameterList`.
- **A2 ✓** State that is not learned (running statistics, masks, constants) goes in
  `register_buffer`: it follows `.to()` and is saved. Use `persistent=False` for what can be recomputed. A
  plain tensor attribute stays on its old device and dtype and is not saved.
- **A3 ✓** `F.dropout(x, p)` is active even in `eval()` because `training` defaults to `True`. Use
  `nn.Dropout`, or pass `training=self.training`.
- **A4 ✓** BatchNorm in train mode updates its running statistics on every forward, under `no_grad` too,
  and fails with one value per channel (batch of 1 without spatial size). Use `drop_last=True` for
  training loaders, and GroupNorm or LayerNorm for small batches.
- **A5 ✓** `model.train()` is recursive: it switches a frozen pretrained submodule back to train mode
  (BatchNorm drifts, dropout turns on). Override `train()` in the wrapper to keep the frozen part in
  `eval()`, or call `.eval()` on it after every `model.train()`.
- **A6 ✓** Call `module(x)`, never `module.forward(x)`: the direct call skips hooks.
- **A7 ✓** Build the optimizer after the model is final (layers replaced, frozen parts frozen, moved to
  its device). An optimizer built earlier still points at the old parameters and the new layer never
  trains. Test it with `optimizer_coverage(model, *optimizers)`: every trainable parameter in exactly one
  optimizer group, no frozen one.
- **A8 ✓** `torch.compile(model)` returns a wrapper whose `state_dict` keys start with `_orig_mod.`. Save
  and load the original module's state dict so checkpoints work with and without compilation.
- **A9 ✓** A bias right before a normalisation layer is cancelled by it (its gradient is rounding noise):
  build such convolutions and linear layers with `bias=False`.

## 6. Optimizers and schedules (O)

- **O1 ✓** Weight decay means `AdamW`. `Adam(weight_decay=...)` adds an L2 term inside the adaptive
  step, so Adam normalises it: with a zero loss gradient and `wd=1e-4`, Adam moves the weight by about
  `lr` (0.01), AdamW by `lr * wd` (1e-6).
- **O2 ✓** No weight decay on biases, normalisation scales and other vectors: build two groups with
  `decay_groups(model, wd)` from `tools/mlcheck.py` (decay for `ndim >= 2`, none below; frozen parameters
  left out).
- **O3 ✓** Use the multi-tensor optimizer implementations. PyTorch picks `foreach` by default only for
  CUDA tensors; on CPU the default is the per-parameter loop, so pass `fused=True` (or `foreach=True`).
  Same weights up to rounding; on 400 small tensors on CPU a step took 11 ms with the loop, 7.5 ms with
  foreach and 2.8 ms fused.
- **O4** Learning rate: linear warmup over the first 1-5 % of steps, then cosine or linear decay. Save
  and restore the scheduler with the optimizer (R2). Step a per-iteration schedule every iteration and a
  per-epoch schedule once per epoch, never both.

## 7. Numerics and losses (N)

- **N1 ✓** `F.cross_entropy` and `nn.CrossEntropyLoss` take raw logits (they apply `log_softmax`). A
  softmax before them puts a floor under the loss (1.46 for 10 classes, however confident the model is)
  and shrinks the gradients.
- **N2 ✓** Use the stable fused forms: `binary_cross_entropy_with_logits`, `log_softmax`, `logsumexp`,
  `softplus`. `sigmoid` then `binary_cross_entropy` saturates: at logit 30 with label 0 its gradient is
  0.0 instead of 1.0, so the model stops learning exactly where it is most wrong.
- **N3 ✓** Shapes broadcast silently: `(pred - target) ** 2` with shapes `(N, 1)` and `(N,)` is `(N, N)`.
  `F.mse_loss` warns, a hand-written loss does not. Assert `pred.shape == target.shape` in every loss.
- **N4 ✓** float16 overflows above 65504: the sum of 25k squares of values around 2 is inf in float16.
  bfloat16 has float32's range but an 8-bit mantissa: a running bfloat16 sum of 1000 ones stops at 256.
  Do reductions, statistics and losses in float32 (`x.float()`).
- **N5 ✓** CPU `autocast(dtype=torch.bfloat16)` runs linear and conv layers in bfloat16 and some losses
  (`mse_loss`, `cross_entropy`) in float32, but `sum` and `softmax` stay bfloat16. Cast to float32
  before your own reductions and losses.
- **N6 ✓** `uint8` arithmetic wraps (200 + 100 = 44); `/` promotes to float, `+` and `*` do not. Convert
  images with `x.float() / 255` before any arithmetic.
- **N7 ✓** `torch.from_numpy` and `.numpy()` share memory with the array; `torch.tensor(array)` copies.
  Copy when the other side may be modified.
- **N8 ✓** Float addition is not associative (`(1e8 - 1e8) + 1 = 1` but `1e8 + (-1e8 + 1) = 0` in float32),
  so the same math in another order, thread count or kernel differs in the last bits. Compare with
  stated tolerances (V6).

## 8. Data (D)

- **D1 ✓** DataLoader workers seed torch, `random` and NumPy each from a base seed drawn from the main
  process's torch generator, plus the worker id. So `torch.manual_seed` makes worker augmentations
  reproducible and the workers draw different numbers. Each worker runs torch with 1 thread. For a
  loader independent of the global generator, pass `generator=torch.Generator().manual_seed(s)`.
- **D2 ✓** With the `forkserver` or `spawn` start method the dataset is pickled into each worker:
  lambdas, local functions and open file handles in it fail. Python 3.14 made `forkserver` the default
  on Linux (it was `fork`); macOS and Windows use `spawn`. Keep datasets and transforms module-level and
  picklable, and protect script entry points with `if __name__ == "__main__":`.
- **D3** Feed the step: `num_workers > 0`, `persistent_workers=True`, `pin_memory=True` with
  `non_blocking=True` copies on CUDA. Do deterministic heavy preprocessing once and cache it (this repo
  caches the frozen encoder's latents in float16); keep only random augmentation online. Measure the time
  a step waits for data; above about 5 % of the step, fix the loader first.
- **D4** No leakage: split by video, scene or source, never by frame (neighbouring frames are near
  duplicates). Compute normalisation statistics on the training split only. Do not tune on the test set.
- **D5** Draw augmentation randomness from an explicit `torch.Generator` passed in, so a batch can be
  reproduced from its seed (this repo does this in the training loops).

## 9. Reproducibility and checkpoints (R)

- **R1 ✓** Same seed, same code, same CPU and thread count: bit-identical weights. Seed once at start
  (`torch.manual_seed`, `random.seed`, `np.random.seed`), and prefer explicit generators
  (`torch.Generator`, `np.random.default_rng`) passed to the code that draws.
- **R2 ✓** A resumable checkpoint holds the model, the optimizers, the schedulers, the grad scaler, the
  EMA weights, the step, the RNG states (`torch.get_rng_state()`, NumPy and `random` if used) and the data
  position. Then 5 + 5 resumed steps equal 10 straight steps bit for bit; without the optimizer state or
  the RNG state they do not. Test resume this way.
- **R3 ✓** `torch.load` is `weights_only=True` by default (since PyTorch 2.6): tensors, numbers, strings
  and plain containers load; custom objects and NumPy arrays are refused. Save plain dicts of those
  types. Use `weights_only=False` only for files you produced yourself, never for downloads.
- **R4** On CUDA, full determinism needs `torch.use_deterministic_algorithms(True)`, the environment
  variable `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.backends.cudnn.benchmark = False`. It costs
  speed: use it in tests and to debug.
- **R5** Write checkpoints atomically: save to `name.tmp`, then `os.replace` it onto the final name, so
  a crash during the save keeps the previous file intact.
- **R6** Record the config, the git commit, the library versions and the seed with every run. Here the
  MLflow tracking (`docs/mlflow-usage.md`) logs the config as run parameters: make sure what you add is
  logged too.

## 10. Algorithms and complexity (C)

- **C1** Write the time and peak-memory cost of non-trivial new code in its docstring, in the problem's
  sizes (for example "O(T·H·W·K) time, O(H·W·K) memory"). Reject designs whose memory grows with the
  square of the number of pixels, frames or items unless N is bounded and small.
- **C2** Never materialise an N×M or N² intermediate you only reduce: use the identity
  `|a-b|² = |a|² + |b|² - 2a·b` (`torch.cdist`), contract with `einsum` or `matmul` in the cheap order
  (T10), process in chunks whose size bounds the peak, keep running statistics (Welford, running sums)
  instead of storing every sample, use `topk` instead of a full sort, `bincount`, `scatter_add_` and
  `index_add_` instead of loops over groups, sparse matrices for graphs.
- **C3** Compute once: lift invariant work out of loops, cache features of frozen networks, store
  constants as buffers.
- **C4** Prefer a closed-form or classical algorithm when it solves the task (least squares, PCA,
  filters, optimal-transport closed forms, clustering): zero weights, no training, exact. Add learned
  parts only where a learned prior is needed. This project runs on a desktop CPU with a few GB of RAM.
- **C5** Know which operations copy: views (`view`, `expand`, slicing, `permute`) are free; `reshape`
  of a non-contiguous tensor, `contiguous`, `repeat`, `clone`, `cat` and `.to()` to another dtype or
  device copy (M3, M4).

## 11. Time (T)

- **T1 ✓** Vectorise. A Python loop over tensor rows pays the per-operation overhead once per row: row
  norms of a 2000×64 tensor took 6-7 ms in a loop and 0.01 ms vectorised (about 600x).
- **T2** On a GPU, avoid host-device synchronisation inside the step: `.item()`, `.cpu()`, `.tolist()`,
  `print(tensor)`, `if tensor.any():`, `torch.nonzero` and boolean-mask indexing all wait for the GPU.
  Keep running sums on the device and read them once per logging interval.
- **T3 ✓** Never grow a tensor with `torch.cat` in a loop: each call copies everything so far
  (quadratic). Append to a list and concatenate once: 2000 rows took about 0.5 s against 2 ms.
- **T4 ✓** Convolutional networks on CPU (oneDNN) and on tensor-core GPUs prefer `channels_last`:
  convert the model and the input once (`model.to(memory_format=torch.channels_last)`,
  `x.contiguous(memory_format=torch.channels_last)`). 1.3x on a 3-conv forward and backward here; measure
  your own model, it is not always faster.
- **T5 ✓** Use `torch.inference_mode()` for pure inference: it also skips autograd's view and version
  tracking, so it is lighter than `no_grad`. Tensors made inside it can never be saved for backward later
  (it raises), so do not use it for features that feed training.
- **T6** `torch.compile` is worth it only when measured: on CPU it needs a C++ compiler, takes tens of
  seconds per new input shape, and recompiles when shapes change. On this project's decoder training
  step (measured December 2026) it was 20-25 % slower than eager, because of the backward of a bilinear
  upsampling; check before you adopt it.
- **T7 ✓** bfloat16 autocast on CPU is fast only with native bfloat16 units (AVX512-BF16 or AMX; see
  `torch.backends.cpu.get_cpu_capability()` and the CPU flags). Here an MLP step ran about 2x faster
  (9-10 ms down to 4-5 ms) with a relative error of 5e-3; on a CPU without them it is usually slower.
  Measure on the target machine.
- **T8 ✓** On NVIDIA GPUs (Ampere and later), TF32 is off for matmuls and on for cuDNN convolutions by
  default. Turn it on for matmuls with `torch.backends.cuda.matmul.fp32_precision = "tf32"` (the
  `allow_tf32` flags are being deprecated). Set `torch.backends.cudnn.benchmark = True` when input shapes
  are fixed.
- **T9** CPU threads: `torch.set_num_threads` to the number of physical cores for the training process;
  DataLoader workers already run with 1 thread each (D1). Do not stack process pools on top of torch's
  thread pool without counting cores, and start such pools with `forkserver` or `spawn`: a pool forked
  after torch's threads have started can hang.
- **T10 ✓** The order of a matrix chain sets its cost: `(A @ B) @ v` is O(n³), `A @ (B @ v)` is O(n²)
  (about 50x at n = 1024).

## 12. Memory (M)

- **M1 ✓** In training, memory is mostly the activations that autograd saves for backward; they live
  until `backward()` frees them. Measure them, device-independently, with `saved_tensor_bytes(fn,
  exclude=model.parameters())` from `tools/mlcheck.py`. Under `no_grad` nothing is saved.
- **M2 ✓** Activation checkpointing (`torch.utils.checkpoint.checkpoint(block, x,
  use_reentrant=False)`) trades recomputation for memory: saved activations went from 36 MB to 4 MB with
  the same gradients, and the step took 15-20 % longer. Always pass `use_reentrant` (it warns, and will raise in
  a future release, without it). On CPU, check the peak RSS too: saved bytes and peak are not the same
  thing.
- **M3 ✓** `expand` is a free view (stride 0); `repeat` allocates the full tensor. Broadcast instead of
  repeating.
- **M4 ✓** After `permute` or `transpose`, `view` raises and `reshape` copies silently. Know when you
  copy (C5).
- **M5 ✓** Pairwise computations: broadcasting `(a[:, None] - b[None])` materialises N·M·D floats (250 MB
  for 1000×1000×64), `torch.cdist` only the N·M result (11 MB). For larger N, loop over row chunks.
- **M6** Release early: do not keep lists of tensors that carry a graph (detach what you log), `del`
  large intermediates before the next large allocation, keep `set_to_none=True`.
- **M7** Store caches in the lowest precision the consumer tolerates (float16 latents take half the
  space of float32), after checking the value range (N4).
- **M8** Out of memory: smaller batch plus gradient accumulation (L3), activation checkpointing (M2),
  bfloat16 autocast where the hardware supports it (T7), chunking (M5), then look for leaks (L6).

## 13. Measuring (B)

- **B1 ✓** Time with warm-up and repeats and report the median: the first call pays lazy initialisation
  and allocation (a convolution's first call took 1.5-2x its median). `bench(fn)` in `tools/mlcheck.py`
  returns the first call, the median and the quartiles. `torch.utils.benchmark.Timer` defaults to
  `num_threads=1`: set it, or you measure a single core.
- **B2** On CUDA, synchronise before reading the clock (`bench` does), and measure memory with
  `torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()`.
- **B3 ✓** CPU peak memory cannot be compared inside one process: the high-water mark keeps the earlier
  peak (a 64 MB tensor measured after a freed 512 MB one reads +513 MB, +65 MB in a fresh process). Use
  `peak_rss_mb(work, setup)`, which runs each variant in a fresh interpreter.
- **B4** Report the hardware, thread count, PyTorch version, shapes, dtype, warm-up, repeats and the
  median with its spread, before and after under the same conditions. Differences under about 5 % are
  noise until repeated. Measure a training step's memory after a few warm-up steps: the allocator's peak
  keeps rising over the first ones.
- **B5** Profile before optimising: `torch.profiler.profile(activities=[ProfilerActivity.CPU],
  record_shapes=True, profile_memory=True)`, then `key_averages().table(sort_by="self_cpu_time_total")`.
  Optimise the top entry first; a part that takes 5 % of the time can save at most 5 %.

## 14. Software engineering (S)

- **S1** Structure: modules are `nn.Module`s with a pure `forward` (no I/O, no logging); losses are pure
  functions of tensors; data is a `Dataset` plus transforms; one training function per stage owns its
  optimizers, schedulers, checkpoints and logging; configuration lives in TOML files read into
  dataclasses; scripts are thin command lines. Follow the existing layout (section 17).
- **S2** One implementation per concept. Extend the existing helper instead of writing a near copy; when
  two places need the same code, move it to `stwm_utils/`.
- **S3** Every hyper-parameter is a named config key with a default and a unit, read once; no magic
  numbers inside functions. Validate the config early with a message that says what to change.
- **S4** Document shapes, dtypes and value ranges at every module boundary (`z: (B, C, H, W) float32,
  standardised latents`) and assert the cheap ones.
- **S5** No hidden state and no hard-coded device: randomness comes from generators passed as
  arguments; new tensors take device and dtype from their inputs (`x.new_zeros`, `torch.zeros_like`,
  `device=x.device`); never write `.cuda()` or `"cuda"` inside a module.
- **S6** Type hints, small functions, a module docstring that says what the file is for, comments that
  explain why and not what. Match the style of the surrounding code.
- **S7** Stable interfaces: changing a public function, a checkpoint key, a config key or a CLI flag
  means updating every caller, the tests and the docs, and keeping old checkpoints loadable (or bumping a
  format version with a clear error).
- **S8** No new dependency without a real need and the owner's agreement; prefer what is already in
  `pyproject.toml` (torch, NumPy, SciPy, scikit-learn, OpenCV).
- **S9** Fail fast and loudly: no bare `except`, no silent fallback that changes results, error messages
  that name the bad value and the fix.
- **S10** Command lines: `--help` holds a one-line summary, usage examples and the options in titled
  argparse groups; each option says what it does and its default; no prose paragraphs. Every new flag
  also goes in the tables of `docs/usage.md`.
- **S11** Docs: the README is an article for outside readers (the task, what was tried, what came out and
  why it falls short) without commands. How the model works, what it costs and how it was tested live in
  `docs/version-1.2.md`, commands in `docs/usage.md`. Update the docs in the same change as the code.
- **S12** Commits and pull requests: one concern per commit, with a message that says why. A PR
  description is written for an outside reader: what changed, why, the evidence, what is not tested.
  Never put private information, machine names, session links or tool attributions in commits, PRs,
  issues or code.

## 15. Debugging playbook

| Symptom | Check, in this order |
|---|---|
| Loss is NaN or inf | inputs finite; learning rate 10x lower; `log`, `sqrt` or division near 0 (add eps, N2); float16 overflow (N4); then `detect_anomaly` (L10) |
| Loss does not go down | overfit one batch (L8); gradients reach the parameters (G8, G6, A1, A7); `zero_grad` and `step` both called (G1); loss sign; schedule order (L2); inputs and labels aligned (look at a batch) |
| Training loss fine, validation bad | eval mode (L5, A3, A5); leakage or a split mismatch (D4); different preprocessing for validation; a metric bug (test it on a hand case) |
| Unstable or oscillating | learning rate and warm-up (O4); gradient clipping (L1); BatchNorm with small batches (A4); for GANs the balance of the two players (G5) |
| Memory grows every step | loss tensors accumulated (L6); lists of tensors with a graph (M6); `retain_graph` (G9) |
| Out of memory | M8 |
| Slow | profile (B5); data wait (D3); Python loops (T1, T3); synchronisations (T2); threads (T9); `channels_last` (T4) |
| Not reproducible | seeds and generators (R1, D1, D5); thread count (N8); CUDA kernels (R4) |
| Resumed run differs | optimizer, scheduler, scaler or RNG state missing from the checkpoint (R2) |

## 16. Tricks that usually help

Each one still needs evidence on this model before it is kept (V2).

- Learning rate: warm-up then cosine decay (O4); with a larger batch, a larger rate (about linear for
  SGD, about square-root for Adam).
- AdamW with betas (0.9, 0.999); for GANs a lower beta1 (0.5 or 0) and betas (0.5, 0.99) are common.
  Weight decay 0.01-0.1 on matrices only (O2).
- Clip the global gradient norm (1.0 is a common start) and log the norm before clipping.
- Evaluate and ship an exponential moving average of the weights (`lerp_` under `no_grad`, buffers
  copied; `train_semantic` does it), which is smoother than the last iterate.
- Initialise the last layer of each residual branch at zero so the network starts close to the identity;
  `bias=False` before a normalisation layer (A9).
- GroupNorm or LayerNorm when the batch is small (A4).
- GANs with little data: the same differentiable augmentation on real and fake inputs, adapted to the
  critic's overfitting (ADA), an R1 penalty on real inputs, detached fakes in the critic step (G5).
- bfloat16 autocast where the hardware has it (T7); float16 only with a `GradScaler` (L4).
- Cache the outputs of frozen networks once (in float16, M7) instead of recomputing them every step.
- Label smoothing (0.1) when a classifier becomes over-confident.

## 17. This repository

- **Purpose.** Semantic STWM: label-free video style transfer in the latent space of a frozen encoder.
  The experiment is closed: version 1.2 trains well and cannot turn objects into analogues (README).
  Design constraints: no attention, no transformers, no diffusion; training and inference on a desktop
  CPU with a few GB of RAM.
- **Layout.** `stwm/` the semantic model, its loss and training stage; `stwm_utils/` shared
  code (encoders, decoder and its training stage, data, optical flow, entity trees, MLflow tracking);
  `scripts/` command lines (`train.py`, `stylize.py`, dataset downloaders); `configs/` (`semantic.toml`
  real runs, `smoke.toml` tiny runs for tests, `mlflow.yaml` tracking); `tests/`; `docs/` (usage,
  MLflow, version 1.2, open problems, past versions); `tools/` these guidelines' checks and test helpers.
- **Commands.** `uv sync --extra dev` (CPU PyTorch wheels), `uv run pytest` (about a minute on 4
  cores), `uv run python tools/check_guidelines.py` (under a minute; `--fast` skips the timing and
  memory checks; `--list` shows every check).
- **Reference implementations.** A training step with set-to-none, a warm-up and cosine rate, clipping, an
  EMA and draws seeded by (seed, step): `train_semantic` in `stwm/semantic.py`. Frozen pretrained encoder
  (`requires_grad_(False).eval()`): `stwm_utils/encoders.py`. Smoke checkpoints built once per test
  session: `tests/conftest.py`.

## 18. Keeping this file true

- A new rule gets the next free ID in its section. If it states how PyTorch, NumPy or Python behaves,
  mark it ✓ and add a `@rule("ID")` check to `tools/check_guidelines.py` that makes the pitfall happen
  and shows the fix; a reusable helper goes in `tools/mlcheck.py`. The `IDS` check fails when the marked
  rules and the checks disagree.
- After upgrading PyTorch or Python, run `python tools/check_guidelines.py`; fix the rule or the check
  that fails, and update the numbers quoted here when they move.
