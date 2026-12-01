# Changelog

## Unreleased

- Added a trainable sentence-pair classifier with JSON checkpoints, prediction explanations and a CPU tutorial.

## 1.4.0 — 2026-11-01

- Added sentence encoders, trainable angle scaling and sentence-pair overlap circuits.
- Added exact all-zero readout probabilities, feature and weight sensitivities, and comparisons across training checkpoints.
- Added sentence-pair examples with classical baselines. The core runtime requires only NumPy.
- CUDA hardware validation was outstanding at release.

## 1.3.0 — 2026-10-24

- Added circuit explanations, probability gradients, distribution and image GAN examples, and molecular visualization with H₂ energy calculations.
- Added interactive maze and quantum-walk examples with classical comparisons.
- Added an optional Amazon Braket interface for circuit translation and execution. Cloud jobs were tested with mocks.

## 1.2.0 — 2026-10-17

- Add visual quantum-versus-classical sine regression with prediction/loss/error
  plots, held-out evaluation, multiple seeds and a matched sinusoidal baseline.
- Repair malformed notebook JSON and update all eight tutorials for 1.2.0.

- Remove all latency metrics from correctness/smoke reports. Warm every engine
  equally for performance and sample memory in a separate fresh subprocess.
- Optimize NumPy single-wire rotations/diagonals and exact Pauli/damping noise,
  cache compiled channel recognition and avoid RNG setup for exact zero-shot runs.
- Publish a newly measured unoptimized baseline and matched optimization results.

- Retain numeric RX/RY/RZ/P/CP angle labels through binding, composition,
  conditions and inverses; expose logical depth and operation/gate counts.
- Add optional PNG/PDF export from the native SVG renderer.
- Add basis/angle encoding, configurable entangling and variational layers,
  data reuploading, symbolic gradients, examples and a bilingual notebook.
- Add independent dense-oracle correctness and CPU performance comparisons
  against optional Qiskit Aer and PennyLane development dependencies, with
  raw accuracy/timing/RSS reports and a correctness-only CI gate.

## 1.1.0 — 2026-10-16

- Add native text/SVG circuit drawing, Jupyter display, export, wrapping, and
  quantum/classical wire support without additional dependencies.

- Add quantum order finding and Shor factorization with resource estimates,
  explicit result metadata, deterministic seeds, tests, and a runnable example.
- Replace dense modular matrices and the initial 31 limit with permutation-index
  gates and memory preflight checks; validate quantum factoring through 77.
- Add Circuit.permutation across NumPy/PyTorch execution, compilation, inverses,
  density matrices, trajectories, and dynamic conditions.

## 1.0.0 — 2026-10-16

First stable public release under the MIT license.

### Features

- NumPy CPU and optional PyTorch CPU/NVIDIA CUDA simulation.
- Noiseless statevectors, exact density matrices and batched noisy trajectories.
- Circuit functions, symbolic parameters, sweeps, prepared execution and built-in algorithms.
- Parameter-shift gradients, Adam/SGD, small learning models and VQE examples.
- Mid-circuit measurement, reset, classical feed-forward and teleportation.
- Seven English/Burmese notebooks, current feature guides and the public 1.x API policy.

## Development history

## 0.6.0

Seven tested English/Burmese notebooks and a notebook execution runner. Runtime
features unchanged from v0.5 except version identifier.

## 0.5.0

Mid-circuit measurement, reset, single-bit feed-forward, exact classical/density
branching, sampled dynamic histories, joint counts and teleportation.

## 0.4.0

Parameters, gate-local analytic gradients, Adam/SGD, regression, binary
classification and VQE demonstrations.

## 0.3.0

Device-local RNG and noise branch sampling, Pauli/damping specializations, local
gate kernels, CPU threading controls and stricter numerical parity checks.

## 0.2.0

Parameters/sweeps, prepared execution, bounded gate cache and batched trajectories.

## 0.1.0

Own circuit engine, NumPy/optional Torch backends, statevector/density/trajectory
simulation, single-qubit channels, reusable algorithms and examples.
