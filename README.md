# NexQus SDK

NexQus is a Python SDK for building and simulating quantum circuits. Run circuits on a CPU with NumPy, model noise with density matrices or trajectories, and use parameterized gates to train small quantum models. An optional PyTorch backend supports CPU and NVIDIA CUDA execution.

## Install

Requires Python 3.10 or newer.

```bash
python -m pip install nexqus-sdk
```

## Your first circuit

Create a Bell pair and sample it 1,000 times. The two qubits give matching outcomes: approximately half the shots are `00` and half are `11`.

```python
from nexqus import Circuit, Simulator

q = Circuit(2).h(0).cx(0, 1)
result = Simulator().run(q, shots=1000, seed=42)
print(result.probabilities)       # [0.5, 0, 0, 0.5], up to roundoff
print(result.counts)              # samples of 00 and 11
print(result.expectation('ZZ'))   # approximately 1
```

## Documentation

- [Start here](notebooks/00_start_here.ipynb) · [Notebook guide](notebooks/README.md)
- [API reference](docs/API.md) · [Measurement and feed-forward](docs/DYNAMIC_CIRCUITS.md) · [GPU setup](docs/GPU.md)
- [Learning and gradients](docs/LEARNING.md) · [QML templates](docs/QML_TEMPLATES.md) · [Explaining circuit outputs](docs/EXPLAINABILITY.md)
- [Examples](examples/) · [Benchmarks](benchmarks/README.md) · [Release history](CHANGELOG.md)

To run the notebooks, use a source checkout matching your installed release and install the tutorial dependencies with `python -m pip install -e ".[tutorial]"`. See the changelog’s Unreleased section for features available only in the development checkout.

A [Burmese quickstart](docs/BURMESE_QUICKSTART.md) is also available for readers who prefer to learn in Burmese.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and tests. NexQus is distributed under the [MIT license](LICENSE).
