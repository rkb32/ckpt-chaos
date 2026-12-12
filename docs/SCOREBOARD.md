| Target | Crash points | PASS | HARD_FAIL | SILENT_DIVERGENCE | LOST_WORK | CONTROL_FAIL | Versions |
|---|---|---|---|---|---|---|---|
| accelerate Accelerator.save_state (CPU, 1 process) | 8 | 3 | 5 | 0 | 0 | 0 | - |
| torch.distributed.checkpoint (gloo, 2 ranks) | 6 | 0 | 6 | 0 | 0 | 0 | - |
| HF Trainer, GPT-2 tiny (1 process) | 12 | 3 | 9 | 0 | 0 | 0 | torch 2.14.1+cpu, transformers 5.18.0, lightning 2.6.6 |
| Keras 3, torch backend (CPU) | 11 | 7 | 4 | 0 | 0 | 0 | torch 2.14.1+cpu, transformers 5.18.0, lightning 2.6.6 |

The HF Trainer row is the 12-point sampled run `20261206-213324`. Point #1 (`os.mkdir:out`) failed there because of a wrapper bug. Its rerun, `20261206-221325`, passed, so the row counts it as PASS (3 PASS = #1, #15, #80).
