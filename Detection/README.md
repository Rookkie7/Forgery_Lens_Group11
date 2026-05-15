# Detection Baselines

This folder is reserved for the original RIGID and WaRPAD baseline implementations.

In the final integrated system, the runnable wrappers are implemented under:

- `DCIC/inference/models/rigid.py`
- `DCIC/inference/models/warpad.py`

The two wrappers expose RIGID and WaRPAD through the same FastAPI inference schema used by DINO-CNN and FakeShield.
