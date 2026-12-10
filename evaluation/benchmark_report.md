# Benchmark Report: Baseline vs Hybrid AI

Evaluated on **13** real open-source bugs across `{'pallets/flask': 3, 'pytest-dev/pytest': 10}`.

| Strategy | Top-1 (%) | Top-5 (%) | Top-10 (%) | MRR | MAP | Test Reduction (%) | Fault Coverage (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| IR / Keyword Only | 7.69 | 15.38 | 23.08 | 0.1122 | 0.1122 | 20.52 | 92.31 |
| Graph / ML Only | 0.0 | 7.69 | 15.38 | 0.0551 | 0.0551 | 20.52 | 92.31 |
| Hybrid AI (Zero-Shot) | 7.69 | 23.08 | 23.08 | 0.1115 | 0.1115 | 20.52 | 92.31 |
| Hybrid AI (Fine-Tuned) | 7.69 | 15.38 | 23.08 | 0.1239 | 0.1239 | 20.52 | 92.31 |
