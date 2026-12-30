# Development baseline

Start with [the handoff](docs/agent-handoff.md) for current behavior, user
decisions, evidence and outstanding work. Preserve terminal stdout/stderr,
native tracebacks and explicit backend telemetry. The saliency baseline is
DeepGaze MR with the phase-1 modular backend interface.

Use **Python 3.13+** for development, installation and verification. Keep
`requires-python` at `>=3.13`, as selected on 2026-10-08. Do not constrain new
work for Python 3.12 or earlier. Record the versions actually tested. Check
accelerator wheels against the actual Colab interpreter, PyTorch/torchvision
builds and GPU, not the Python version alone.

## Choose the relevant guide

- For local checks and regression triage, use the [test guide](docs/new-testing-plan.md).
- Before refactoring configuration, decoder fallback or scheduling, read the
  [refactor plan](docs/refactor-plan.en.md). Its target behavior is not current behavior.
- For pending GPU checks and collector commands, follow the [T4 procedure](docs/t4-validation.md).
  For 4K source eligibility and human review, follow the [portrait plan](4K人像測試_PLAN.md).

Use the [report index](docs/agent-handoff.md#歷史報表索引) for evidence of
specific versions, not instructions to replay. CPU passes, CUDA skips and
models with zero real calls do not establish T4 validation.
