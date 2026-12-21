# SwiftMLE

This repository keeps two machine-learning agents under `Agent/`:

The four shared components at the repository root are `HWKD/`, `nn-model-preflight-checker/`,
`localml_scheduler/` and `PerfSeer-predictor/`. Initialize the pinned dependencies after checkout.

```bash
git submodule update --init --recursive
```

The [scheduler](https://github.com/JustinLinKK/Impact-Aware-Single-GPU-Scheduling/tree/oct_proposed_v5_1_1)
and [checker](https://github.com/JustinLinKK/Staged-Training-Validation) have separate source
repositories. Publish changes in the component repository first, then commit the updated
submodule pointer here. Use the recorded commits for reproducible runs.

The current checker uses a shared execution contract, reduced CPU workload and speculative
static admission with four concurrent checks by default. Follow the
[MLEAgent integration guide](Agent/MLEvolve/docs/model_preflight_admission.md) for generation,
PASS_INCONCLUSIVE/BLOCK_INCONCLUSIVE handling, background completion and cancellation.
The canonical `nn-model-preflight-checker` and legacy `Preflight_checker` gitlinks pin the same
checker revision. Updating them supplies the checker; each agent still needs the lifecycle
integration described in the guide.

ML-Master plugins are opt-in through `LIGHTNING_PLUGINS`, e.g.
`LIGHTNING_PLUGINS=preflight,scheduler,predictor,hwkd`. The preflight adapter
performs static-source and hardware checks only; arbitrary generated scripts
do not provide the model/fixture contract needed for a full CPU check. The
preflight target must be set explicitly with `LIGHTNING_GPU_PROFILE`; guessing
a GPU would make hardware checks misleading. The

Predictor adapter needs an explicit model entry class and JSON input shapes
(`LIGHTNING_PREDICTOR_ENTRY` and `LIGHTNING_PREDICTOR_INPUT_SHAPES`) before it
can estimate a candidate. Its predictions are recorded, not yet used for
scheduler admission. Hardware guidance requires the isolated HWKD branch's
pinned graph environment variables. Scheduler execution uses an opaque script
runner and does not permit unsafe checkpoint-dependent co-location trials.

# Experiment Settings

> Make sure you agree to consents on Kaggle before experiments

- Devices: A100-80GB-PCIe-4.0-16x, A10 (16 CPU cores)

- Models: Gemini-4-Neon-High, Deepseek-V4.1-Flash-0813

- Agents
    [NOTES]: Configs are different for A10 and A100

    - MLEvolve(`./Agent/MLEvolve/config/MLEvolve_config.yaml`)
    - ML-Master(`./Agent/ML-Master/utils/ML-Master_config.yaml`)

- Random Seed: 2026

* Tasks
    - Vision: petfinder-pawpularity-score, cassava-leaf-disease-classification, uw-madison-gi-tract-image-segmentation
    - Audio: seti-breakthrough-listen, freesound-audio-tagging-2019
    - NLP: google-quest-challenge , chaii-hindi-and-tamil-question-answering , detecting-insults-in-social-commentary
