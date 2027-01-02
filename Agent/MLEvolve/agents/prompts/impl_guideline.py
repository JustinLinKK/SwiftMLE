"""Implementation guideline."""

import os
import time
from pathlib import Path

import humanize

def get_impl_guideline_from_agent(agent):
    """Build implementation guideline from agent config."""
    tot_time_remaining = agent.acfg.time_limit - (time.time() - agent.start_time)
    exec_timeout = int(min(agent.cfg.exec.timeout, tot_time_remaining))
    target_wall_seconds = getattr(agent.acfg, "target_wall_seconds", None)
    target_remaining = (
        max(0, int(target_wall_seconds - (time.time() - agent.start_time)))
        if target_wall_seconds is not None
        else None
    )
    steps_remaining = agent.acfg.steps - agent.current_step
    paired_v511_evidence = os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") == "1"
    if ((paired_v511_evidence or target_remaining is not None)
            and getattr(agent, "journal", None) is not None):
        if paired_v511_evidence:
            from utils.candidate_progress import non_draft_candidate_progress

            executed = non_draft_candidate_progress(agent.journal).executed
        else:
            from localml_scheduler.experiment_progress import CandidateProgress

            executed = CandidateProgress.from_journal(agent.journal).executed
        steps_remaining = max(0, agent.acfg.steps - executed)
    guideline = get_impl_guideline(
        tot_time_remaining=tot_time_remaining,
        steps_remaining=steps_remaining,
        exec_timeout=exec_timeout,
        expose_prediction=getattr(agent.acfg, "expose_prediction", False),
        k_fold_validation=getattr(agent.acfg, "k_fold_validation", 0),
        pretrain_model_dir=getattr(agent.cfg, "pretrain_model_dir", ""),
        target_wall_remaining_seconds=target_remaining,
    )
    data_dir = Path(str(getattr(agent.cfg, "data_dir", "")))
    task_dir = (
        data_dir.parent.parent.name if data_dir.name == "public" and data_dir.parent.name == "prepared"
        else data_dir.parent.name if data_dir.name == "public"
        else data_dir.name
    )
    paired_v511_evidence = os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") == "1"
    adapter_guidance = (
        os.environ.get("LIGHTNING_PREFLIGHT_ADAPTER_GUIDANCE") == "1"
        or bool(os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip())
        or paired_v511_evidence
    )
    if adapter_guidance and task_dir == "petfinder-pawpularity-score":
        guideline["Implementation guideline"].extend([
            "**PetFinder staged CPU preflight contract (only when faithfully implementable):**",
            "• Keep import-time code to imports, literal constants, and function/class definitions; put training, validation, and submission execution under `if __name__ == '__main__':`.",
            "• Define a top-level zero-argument `CandidateAdapter` with these exact instance methods: build_model(self, context), build_optimizer(self, model, context), build_train_batch(self, scenario, device), build_validation_batch(self, scenario, device), training_step(self, model, batch, context), and validation_step(self, model, batch, context). Reuse the same model constructor, optimizer, loss, transforms, and forward path used by the actual candidate; never use a synthetic proxy model or different objective.",
            "• training_step must return a scalar loss tensor with gradients. Do not call backward() or optimizer.step() inside training_step; the CPU checker owns those actions. Do not convert the loss with float() or .item() before returning it.",
            "• For a single-size image model, define one top-level literal IMG_SIZE (32–1024), use that same image size in the actual candidate's training transform and in CandidateAdapter.build_train_batch(scenario, device), and do not reassign IMG_SIZE or silently substitute an adapter-only size. Read the small real PetFinder public `train.csv` and images at Path(__file__).resolve().parent / 'fixture' (the batch method receives no context argument). Produce image [B,3,IMG_SIZE,IMG_SIZE], the same 12 metadata features [B,12] if your model uses them, and a float32 Pawpularity target [B]. For the normal batch of 2, return both fixture images each time: the CPU checker rebuilds that one-batch fixture for two CPU fixture epochs with persistent model and optimizer state. It also tests a batch size of 1 separately. These are not two epochs over the complete competition dataset. If the real training path changes image size dynamically, omit the adapter rather than claiming a mismatched CPU pass.",
            (
                "• If a faithful CPU adapter is impossible for this design, omit CandidateAdapter rather than inventing one; the candidate will not be submitted to the scheduler in this strict staged-preflight run."
                if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1"
                else ("• This paired experiment requires a faithful adapter for source-bound scheduling evidence. If this design cannot expose one, choose a compatible real model and training path before submitting code; never invent a proxy adapter."
                      if paired_v511_evidence else
                      "• If a faithful CPU adapter is impossible for this design, omit CandidateAdapter rather than inventing one; the staged result will be explicitly inconclusive and the graphics-processing-unit run will proceed after static preflight.")
            ),
        ])
        if paired_v511_evidence:
            guideline["Implementation guideline"].extend([
                "**Paired A10G training evidence (identical in native and scheduled arms):**",
                "• Source-bound training evidence is a required part of every generated candidate in this paired experiment. Write the actual CandidateAdapter, fixed update plan, loader, and literal V511_WORKLOAD_CONTRACT in the same runnable source before finalizing it. A candidate missing any of these does not test the dynamic scheduler. Choose a simpler genuine FP32 single-learning-rate design when necessary; do not use mixed-precision scaler skips or a proxy model to satisfy the declaration.",
                "• Make CandidateAdapter() constructible in a fresh process before main() runs: its constructor must not read a working file produced by preprocessing or training. Build its training loader from the prepared public input through the same pure preprocessing path and same row count used by real training on both CPU and GPU; do not truncate CPU rows or change batch count by device. Keep top-level assignments literal or safe pathlib constants; compute derived constants inside functions. The isolated predictor must import the source and build the actual model, optimizer, batch and loader without executing main().",
                "• The isolated predictor has no network access. Use pretrained weights only from an explicit available local file that the real training path and adapter both load; otherwise create the genuine model with pretrained=False in both paths. Do not let timm or Hugging Face attempt a remote download when building CandidateAdapter.build_model.",
                "• Choose a genuine PetFinder model and training path for which the actual model, optimizer, loss, loader, and batch can be faithfully exposed through CandidateAdapter. If a proposed design prevents that, choose another valid design instead of adding a proxy adapter or silently omitting evidence.",
                "• Use a fixed, finite training plan with these literal names: TRAIN_EPOCHS = a single positive integer literal identical on CPU and GPU (never a device-dependent expression), STEPS_PER_EPOCH = len(train_loader), and TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH. Put all three assignments and the training loop together inside one main() function or the `if __name__ == '__main__':` guard. Train with `for epoch in range(TRAIN_EPOCHS):` containing `for batch in train_loader:` and one direct `optimizer.step()` per batch. Keep the training loop free of if/break/continue, wall-clock exits, early stopping, changing sample counts, and mixed-precision scaler skips; each makes the exact remaining successful-update budget unknowable.",
                "• For a CPU-measurable queued training length, add `CandidateAdapter.build_training_loader(self)` with no other arguments. It must construct the actual deterministic public-data training loader without allocating a GPU tensor. In the same main scope as the training loop, write exactly `train_loader = CandidateAdapter().build_training_loader()` before `STEPS_PER_EPOCH = len(train_loader)` and use that object for every training epoch. Do not replace the direct expression with `adapter.build_training_loader()` or reassign `train_loader`. The isolated CPU check will call the same method; omit it if the real loader depends on GPU state or cannot be built faithfully.",
                "• Use the same model, optimizer, batch recipe, and loss in CandidateAdapter and actual training. Keep the true training code and public validation protocol; do not replace the candidate with a synthetic proxy. If a faithful fixed-update plan is impossible, state that in the generated code rather than claiming an exact update budget.",
                "• Keep one image backbone and choose the actual training batch and image size so BATCH_TRAIN * 3 * IMG_SIZE * IMG_SIZE <= 1500000. The released A10G student cannot profile a larger image tensor; this limit applies equally to both experiment arms and does not authorize changing the public validation split.",
                "• If CandidateAdapter faithfully represents the training step, declare top-level literal `BATCH_TRAIN` and a top-level literal dictionary `V511_WORKLOAD_CONTRACT`. Use version `mlevolve.perfseer_workload.v1`, mode `candidate_adapter`, entry `CandidateAdapter`, adapter `context` and `scenario` dictionaries plus a `batch_spec` matching the adapter's real image/metadata/target tensors with literal dimensions and `$batch` as the first dimension, loss kind `candidate_adapter_training_step`, and training precision `fp32_ieee`, gradient_accumulation_steps 1, the exact optimizer name/hyperparameters (including explicit `foreach` and `fused` for Adam/AdamW), scheduler name, and backend. Use literal values, not variable references. The predictor validates this against the actual adapter; omit the declaration if any field cannot be stated truthfully.",
                "• Exact declaration nesting: `V511_WORKLOAD_CONTRACT` has only top-level `version`, `mode`, `entry`, `adapter`, `loss`, and `training` (plus optional documented fields). Put `context`, `scenario`, and `batch_spec` inside `adapter`; put `{'kind': 'candidate_adapter_training_step'}` in top-level `loss`; put `precision`, `gradient_accumulation_steps`, `optimizer`, `scheduler`, and `backend` inside `training`. Both `training.optimizer` and `training.scheduler` must be literal dictionaries, never strings: use `{'name': 'none'}` for the scheduler when no scheduler is used. Use lowercase `adam`, `adamw`, or `sgd` for `training.optimizer.name`, a single numeric optimizer learning rate, and explicit `foreach`/`fused` values for Adam or AdamW. Do not put `loss` inside `adapter` or place training fields at the top level. If the real optimizer has multiple learning rates or the exact recipe cannot be expressed, omit the contract rather than inventing a scalar rate.",
                "• Contract field shapes must be exact: use the `lr` key, not `learning_rate`, in `training.optimizer`; include its real `weight_decay`, `foreach`, and `fused` settings. Every tensor leaf in `adapter.batch_spec` must be a dictionary such as `{'shape': ['$batch', 3, 224, 224], 'dtype': 'float32'}` when the actual image size is 224; substitute the actual literal image size if it differs. A bare dimension list like `['$batch', 3, 224, 224]` is invalid. Match the nested batch keys and dtypes that `CandidateAdapter.build_train_batch` actually returns.",
            ])
        if os.environ.get("LIGHTNING_CANDIDATE_MEMORY_LIMIT_GIB") == "3":
            for index, line in enumerate(guideline["Implementation guideline"]):
                if line == "• Use DataLoader with num_workers>=2 for speed":
                    guideline["Implementation guideline"][index] = (
                        "• 3 GiB candidate host-memory limit: use DataLoader "
                        "num_workers=0 and persistent_workers=False; do not fork "
                        "large datasets or loaded models, and keep image caches "
                        "file-backed instead of materializing them in every worker."
                    )
                    break
    elif adapter_guidance and task_dir == "cassava-leaf-disease-classification":
        guideline["Implementation guideline"].extend([
            "**Cassava staged CPU preflight contract:**",
            "• Keep import-time code to imports, literal constants, and function/class definitions; put training, validation, and submission under `if __name__ == '__main__':`.",
            "• Define a zero-argument CandidateAdapter with build_model(self, context), build_optimizer(self, model, context), build_train_batch(self, scenario, device), build_validation_batch(self, scenario, device), training_step(self, model, batch, context), and validation_step(self, model, batch, context). Reuse the same model, transforms, optimizer, loss and forward path as actual training, not a proxy.",
            "• Define one literal IMG_SIZE used by the real transform and adapter. Read real labeled train.csv and train_images from Path(__file__).resolve().parent / 'fixture'. Support two CPU fixture epochs with persistent model and optimizer state. Return a scalar training loss with gradients; do not call backward() or optimizer.step() in training_step.",
            ("• A candidate without a faithful admissible adapter will not be submitted in this strict staged-preflight run."
             if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1"
             else "• If a faithful adapter is impossible, omit it; the staged result will be inconclusive and the GPU run may proceed after static preflight."),
        ])
    elif adapter_guidance and task_dir == "uw-madison-gi-tract-image-segmentation":
        guideline["Implementation guideline"].extend([
            "**UW-Madison staged CPU preflight contract:**",
            "• Keep import-time code to imports, literal constants, and function/class definitions; put dataset discovery, training, validation, and submission under `if __name__ == '__main__':`.",
            "• Define a zero-argument CandidateAdapter with build_model(self, context), build_optimizer(self, model, context), build_train_batch(self, scenario, device), build_validation_batch(self, scenario, device), training_step(self, model, batch, context), and validation_step(self, model, batch, context). Reuse the actual segmentation model, image/mask transforms, optimizer, loss, and forward path, not a proxy.",
            "• Define exactly one top-level literal IMG_SIZE (32–1024) and IN_CHANNELS (1 or 3) matching the actual image tensors. Read the six real public class rows for two target slices in Path(__file__).resolve().parent / 'fixture/train.csv'; the fixture also contains each target's adjacent PNG slices under fixture/train/case*/case*_day*/scans/ for three-slice inputs. Decode the same run-length encoded masks used by actual training, including one empty and one positive target; return image [B,IN_CHANNELS,IMG_SIZE,IMG_SIZE] and segmentation targets with the same shape and dtype as real training for batch sizes 2 and 1. The CPU checker runs two epochs on this small real fixture with persistent model and optimizer state, not on the full competition dataset.",
            "• training_step returns a finite scalar loss with gradients; do not call backward() or optimizer.step() in the adapter. Do not call the fixture-only adapter from the GPU candidate's main entrypoint.",
            ("• A candidate without a faithful admissible adapter will not be submitted in this strict staged-preflight run."
             if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1"
             else "• If a faithful adapter is impossible, omit it; the staged result is inconclusive and the GPU run may proceed after static preflight."),
        ])
    elif adapter_guidance and task_dir == "google-quest-challenge":
        guideline["Implementation guideline"].extend([
            "**Google QUEST staged CPU preflight contract (only when faithfully implementable):**",
            "• Keep import-time code to imports, literal constants, and function/class definitions. Put dataset loading, training, validation, and submission execution under `if __name__ == '__main__':`.",
            "• Define a top-level zero-argument CandidateAdapter with build_model(self, context), build_optimizer(self, model, context), build_train_batch(self, scenario, device), build_validation_batch(self, scenario, device), training_step(self, model, batch, context), and validation_step(self, model, batch, context). Reuse the same model, tokenizer, optimizer, all target columns, loss, and forward path as actual training; do not use a proxy model or objective.",
            "• Define one top-level literal MAX_LENGTH (32–2048) used by both real training and the adapter; do not reassign it. Read the three real public rows from Path(__file__).resolve().parent / 'fixture' / 'train.csv', including question_title, question_body, answer, and every target column named by sample_submission.csv. Support batch sizes 2 and 1 and two CPU fixture epochs with persistent model and optimizer state. These are not two epochs over the complete competition dataset.",
            "• training_step returns a finite scalar loss tensor with gradients; never call backward() or optimizer.step() inside it. Offline tokenizer/model loading must use the same verified local cache as the real candidate and must not download during preflight.",
            (
                "• If a faithful adapter is impossible, omit CandidateAdapter; the candidate will not be submitted to the scheduler in this strict staged-preflight run."
                if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1"
                else "• If a faithful adapter is impossible, omit CandidateAdapter; the staged result will be explicitly inconclusive and the GPU run may proceed after static preflight."
            ),
        ])
    if os.environ.get("LIGHTNING_PREFLIGHT_V3") == "1":
        guideline["Implementation guideline"].extend([
            "**Shared Execution Contract (Staged Training Validation v0.4.x):**",
            "• Keep module import free of file I/O, dataset downloads, training, and CUDA calls; run entry logic inside `train(state, context)` under `if __name__ == '__main__':`.",
            "• Define top-level pure-literal `PREFLIGHT_SUBMISSION = {'version': 1, 'kind': 'pytorch', 'entrypoint': 'candidate:train', 'dependencies': [], 'resources': [{'name': 'train', 'kind': 'dataset', 'path': './input/train.csv', 'required': True, 'startup_read': True}], 'inputs': {'source': 'files', 'features': {'x': {'shape': ['batch', 8], 'dtype': 'float32'}}, 'target': {'shape': ['batch', 1], 'dtype': 'float32', 'convention': 'regression'}}, 'settings': {'seed': 42, 'train_batch_size': 16, 'cpu_batch_size': 2, 'precision': 'fp32', 'device': 'cuda', 'parameters': {}}, 'pipeline': {'dataset': 'candidate:dataset', 'transform': 'candidate:transform', 'collate': 'candidate:collate', 'model': 'candidate:model', 'optimizer': 'candidate:optimizer', 'forward': 'candidate:forward', 'loss': 'candidate:loss'}}` (adapt `resources`, `inputs.features`, and `inputs.target` to the active task; never invent synthetic proxies).",
            "• For `kind: 'pytorch'`, implement shared `dataset(context)`, `transform(sample, context)`, `collate(samples, context)` (returning `{'features': ..., 'target': ...}`), `model(context)`, `optimizer(model, context)`, `forward(model, batch, context)`, `loss(outputs, batch, context)`. If declaring held-out validation, include all three with exact signatures: `validation_dataset(context)`, `validation_predict(model, batch, context)`, and `validation_metric(predictions, batch, context)` (`batch` is the collated dict — read `batch['target']`, NOT a raw tensor). Do NOT decorate pipeline hooks with `@torch.no_grad()` or `@torch.inference_mode()` (causes `SUB004`); use `with torch.no_grad():` inside the function body. Preflight runs with `cpu_batch_size=2` by default; standard pretrained `timm` backbones with `BatchNorm` work normally (use `drop_last=True` on train `DataLoader` when needed).",
            "• For non-neural `kind: 'cpu'` models (e.g., LightGBM/XGBoost/Ridge), set `kind: 'cpu'`, `settings.device = 'cpu'`, and expose `dataset`, `transform`, `collate`, `model`, `fit(model, batch, context)`, `predict(model, batch, context)` instead of optimizer/forward/loss. Return 1D numpy arrays (e.g., np.array(texts, dtype=object) of shape (batch,), never a scalar string or raw Python list) for features/targets so batch_size=1 preserves rank 1, and guard fit() for small batches (e.g., min_df=1 when len(X) < 5; skip/fallback tree fit if len(X) < 2).",
            "• For standalone Triton use `kind: 'triton'`, `settings.device: 'cuda'`, `inputs.target: None`, and `pipeline: {'inputs': 'candidate:inputs'}`. The inputs(context) hook returns `{operator_name: (tensor, ...)}`; the entrypoint(state, context) calls each `context['operators'][name](*state.batch[name])` and returns `{name: checked_output}`. For mixed PyTorch/Triton retain `kind: 'pytorch'` and its shared hooks, invoking the bound operators from the real forward/loss path.",
            "• Declare every Triton operator with `backend: 'triton'`, `implementation`, `cpu_reference`, representative `inputs`, `gradient_inputs`, and `triton.kernels` references. List only kernels and candidate JIT helpers used by the submitted path; retain every required forward/backward helper and provide a complete executable fixture reaching each required path. A reference alone is not a fixture. Obtain exact shapes, dtypes, strides, storage sizes and aliases from the actual bounded CPU inputs; do not invent layouts.",
            "• For autotuned kernels, supply one selected real configuration under `triton.configurations` keyed by its kernel reference, including its actual launch parameters; do not run autotuning or invent a configuration. Declare intended GPU/toolchain metadata and actual resource paths. The checking worker resolves omitted or 'auto' required torch/triton/numpy dependency pins from observed package metadata; explicit mismatches, missing packages and optional declarations remain blocked. Missing target, configuration or fixture evidence must remain incomplete.",
            "• Ensure `PREFLIGHT_SUBMISSION['inputs']['features']` keys exactly match the dict keys returned by `collate(samples, context)['features']` (declare `token_type_ids` or extra numeric features if collated), and use `['batch', None]` for dynamically padded sequence tensors (if declaring validation_dataset, pad train and validation batches to the same fixed length in collate(), or omit optional validation_* hooks when using dynamic padding, so DAT001 feature dims match).",
            "• Use schema-valid `dtype` strings only: `bool`, `uint8`, `int8`, `int16`, `int32`, `int64`, `float16`, `float32`, `float64`, `bfloat16`, `string` (never `'str'`), or `dataframe`; for `target.convention` use one of `regression`, `class_index`, `binary`, `multilabel`, `one_hot`. When `convention` is `'class_index'` or `'one_hot'`, you MUST include `'num_classes': <int>` in `inputs.target` (or `SUB001` will reject it).",
        ])
        _v3_task_notes = {
            "petfinder-pawpularity-score": (
                "• For petfinder-pawpularity-score, declare `./input/train.csv` (`startup_read: True`), `./input/train` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); target `Pawpularity` (`shape: ['batch']`, `dtype: 'float32'`, `convention: 'regression'`)."
            ),
            "cassava-leaf-disease-classification": (
                "• For cassava-leaf-disease-classification, declare `./input/train.csv` (`startup_read: True`), `./input/train_images` (`startup_read: True`), `./input/test_images` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); target 5 classes (`shape: ['batch']`, `dtype: 'int64'`, `convention: 'class_index'`, `num_classes: 5`)."
            ),
            "uw-madison-gi-tract-image-segmentation": (
                "• For uw-madison-gi-tract-image-segmentation, declare `./input/train.csv` (`startup_read: True`), `./input/train` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), `./input/test` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); 3-class segmentation mask (`dtype: 'float32'`, `convention: 'multilabel'`)."
            ),
            "seti-breakthrough-listen": (
                "• For seti-breakthrough-listen, declare `./input/train_labels.csv` (`startup_read: True`), `./input/train` (`startup_read: True`), `./input/test` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); binary target (`shape: ['batch']` or `['batch', 1]`, `dtype: 'float32'`, `convention: 'binary'`)."
            ),
            "freesound-audio-tagging-2019": (
                "• For freesound-audio-tagging-2019, declare `./input/train_curated.csv` (`startup_read: True`), `./input/FSDKaggle2019.audio_train_curated` (`startup_read: True`), `./input/FSDKaggle2019.audio_test` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); 80-class multilabel target (`shape: ['batch', 80]`, `dtype: 'float32'`, `convention: 'multilabel'`)."
            ),
            "google-quest-challenge": (
                "• For google-quest-challenge, declare `./input/train.csv` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`), and keep all 30 target columns (`shape: ['batch', 30]`, `dtype: 'float32'`, `convention: 'regression'`)."
            ),
            "chaii-hindi-and-tamil-question-answering": (
                "• For chaii-hindi-and-tamil-question-answering, declare `./input/train.csv` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); QA start/end span target (`shape: ['batch', 2]`, `dtype: 'int64'`, `convention: 'class_index'`, `num_classes: <max_seq_len>` — `num_classes` is required!)."
            ),
            "detecting-insults-in-social-commentary": (
                "• For detecting-insults-in-social-commentary, declare `./input/train.csv` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), and `./input/sample_submission_null.csv` (`startup_read: False`), with `convention: 'binary'` target for AUC evaluation (e.g., `shape: ['batch']` or `['batch', 1]`, `dtype: 'float32'`, matching `collate()['target']`)."
            ),
        }
        if task_dir in _v3_task_notes:
            guideline["Implementation guideline"].append(_v3_task_notes[task_dir])
    enabled = {item.strip().lower() for item in os.environ.get("LIGHTNING_PLUGINS", "").split(",")}
    if "predictor" in enabled and not paired_v511_evidence:
        from localml_scheduler.adapters.predictor_prompt_guidance import calibration_guidance

        advice = calibration_guidance(
            os.environ.get("LIGHTNING_PERFSEER_PEAK_CALIBRATION_PATH")
        )
        if advice:
            guideline["Implementation guideline"].append(advice)
    return guideline


def _format_time(time_in_sec):
    """Format seconds for display."""
    return f"{int(time_in_sec) // 3600}h {(int(time_in_sec) % 3600) // 60}m {int(time_in_sec) % 60}s"


def get_impl_guideline(
    tot_time_remaining: float,
    steps_remaining: int,
    exec_timeout: int,
    expose_prediction: bool = False,
    k_fold_validation: int = 0,
    pretrain_model_dir: str = "",
    target_wall_remaining_seconds: int | None = None,
) -> dict:
    """Build implementation guideline from time and config."""
    impl_guideline = [
        f"**Resource Budget**: Time left ≈ {_format_time(tot_time_remaining)} | Steps left = {steps_remaining} | Max execution time per run = {humanize.naturaldelta(exec_timeout)}",
        "",
        f"**Note:** Code execution MUST complete within {humanize.naturaldelta(exec_timeout)} (hard limit) — any solution exceeding this will be invalid. Within this constraint, prioritize performance and optimization.",
        *(
            [
                "• **Compute-efficient execution**: Target <=180–240s per run (well under the 600s hard timeout) via mixed precision (`torch.amp.autocast('cuda', dtype=torch.bfloat16)` on Ampere+ or `fp16`), dynamic sequence padding to batch max length, vectorized preprocessing, and validation early stopping. During draft and early exploration, use compact fast validation (e.g., 1–3 folds or 2–3 epochs with early stopping) rather than 500s multi-backbone sweeps; reserve heavier multi-fold ensembles only for late top-scoring refinements, and break cleanly with >=60s remaining before the hard timeout so validation and `./submission/submission.csv` always finish."
            ]
            if exec_timeout >= 180
            else []
        ),
        "🎯 **CRITICAL REQUIREMENTS** (Non-Negotiable):",
        "",
        "**1. Model Inference for ALL Predictions**",
        "• EVERY prediction (validation & test) MUST come from trained model's forward pass",
        "• Process: Load data → Preprocess → model.predict()/model.forward() → Save predictions",
        "• ❌ FORBIDDEN: Constants, placeholders, dummy values, empty arrays, statistics, random numbers",
        "• ❌ FORBIDDEN: Fake/mock metric functions (must use real sklearn.metrics or correct manual implementation)",
        "• Why: Shortcuts create fake high validation scores but fail on test (CRITICAL SYSTEM FAILURE)",
        "",
        "**2. Generate submission.csv**",
        "• Path: `./submission/submission.csv` (NOT ./working/submission.csv)",
        "• Content: Model predictions on ALL test samples",
        "• Format: Follow task description exactly",
        "",
        "**3. Print Validation Metric**",
        "• MUST print: `print(f'Final Validation Score: {score}')`",
        "• Score MUST be computed on hold-out validation set using proper metric formula",
        "• CRITICAL CONSISTENCY REQUIREMENT: Ensure that validation and test inference use IDENTICAL processing logic. Any differences in how validation and test data are handled (such as post-processing, reconstruction, or formatting) can cause large performance gaps between validation and test sets. Maintain consistency across all data processing steps for both validation and test phases.",
        "",
        "**4. Preserve Task Semantics in Local Validation**",
        "• Your local validation must evaluate the SAME core task as the final submission, not an easier proxy sub-problem.",
        "• ❌ FORBIDDEN: Silently redefining the task into a simpler objective (for example: multi-target -> single-target, detection -> presence-only classification, ranking -> plain classification, structured prediction -> one-field prediction).",
        "• If the submission predicts structured outputs, your validation metric must cover the key predicted structure rather than only a weak sub-component.",
        "• The validation target, prediction format, and post-processing logic must stay semantically aligned with the required submission format.",
        "",
        "**5. Make Validation Auditable**",
        "• In code and logs, make the validation setup easy to audit: split method, metric formula, predicted target, and any threshold/post-processing used.",
        "• The reported `Final Validation Score` must be computed with the official metric definition, or a task-faithful local implementation of that same metric.",
        "• ❌ FORBIDDEN: Using a proxy metric as the main validation score for model comparison, search ranking, or best-solution selection.",
        "• Do not report a validation score from a metric that ignores critical task dimensions required by the leaderboard.",
        "",
        "📁 **Directories**: Input data in `./input/`, submission in `./submission/`, temp files in `./working/`",
        "",
        "📦 **Packages & Internet**: numpy, pandas, sklearn, torch, transformers, timm, xgboost, lightgbm (all pre-installed). torch.hub.load(), HuggingFace, etc. available during development."
        + (f" Offline models at `{pretrain_model_dir}`" if pretrain_model_dir else ""),
        "",
        "⚠️ **API Compatibility**: LightGBM/XGBoost: ❌ `fit(..., early_stopping_rounds=...)` → ✅ LightGBM: `fit(..., callbacks=[lgb.early_stopping(...)])` ✅ XGBoost: `XGBClassifier(early_stopping_rounds=...)`",
        "• AdamW: ❌ `from transformers import AdamW` (deprecated) → ✅ `from torch.optim import AdamW`",
        "",
        "🚫 **Execution Guidelines**:",
        "• NO tqdm (not installed), NO verbose=1",
        "• Print only 1 line per epoch (minimize logging)",
        "• Use DataLoader with num_workers>=2 for speed",
        "",
        "⚠️  **Self-Check Before Finalizing**:",
        "□ Did predictions pass through model's learned weights during inference? (If NO → INVALID)",
        "□ Did I generate submission.csv in correct path with ALL test predictions?",
        "□ Did I print validation metric as the last line?",
        "□ Did I use the COMPLETE training dataset (not a tiny subset)?",
        "□ Did my local validation preserve the original task semantics instead of a simpler proxy?",
        "□ Is my reported `Final Validation Score` computed with the official metric definition rather than a proxy metric?",
    ]
    if target_wall_remaining_seconds is not None:
        seconds_per_node = target_wall_remaining_seconds // max(1, steps_remaining)
        training_seconds = min(exec_timeout, 180)
        if target_wall_remaining_seconds > 0:
            training_seconds = min(training_seconds, max(1, seconds_per_node - 90))
        impl_guideline[0] = (
            f"**Resource Budget**: Time left ≈ {_format_time(target_wall_remaining_seconds)} "
            f"| Steps left = {steps_remaining} | Max execution time per run = "
            f"{training_seconds} seconds"
        )
        if target_wall_remaining_seconds > 0:
            target_note = (
                f"**End-to-end search target:** {seconds_per_node} seconds end-to-end per node, "
                "including code generation, checks, training, and scoring."
            )
        else:
            target_note = (
                "**End-to-end search target:** The four-hour target has elapsed; "
                "continue producing genuinely executed and evaluated candidates, "
                "not one-second or fake runs."
            )
        impl_guideline[2] = (
            f"{target_note} Design this candidate to finish training, validation, "
            f"and test inference within {training_seconds} seconds on one GPU. "
            "Use one fixed hold-out split, one image backbone, and at most two "
            "training epochs; defer cross-validation and ensembling until after the "
            "50 candidate evaluations. Train on the complete training portion and "
            "score the official validation metric from real model predictions; "
            "do not use a proxy target, fake score, or smaller data sample. "
            "Prefer compact code changes and reuse valid deterministic caches."
        )
    if expose_prediction:
        impl_guideline.append(
            "The implementation should include a predict() function, "
            "allowing users to seamlessly reuse the code to make predictions on new data. "
            "The prediction function should be well-documented, especially the function signature."
        )

    if k_fold_validation > 1:
        impl_guideline.append(
            f"The evaluation should be based on {k_fold_validation}-fold cross-validation but only if that's an appropriate evaluation for the task at hand."
        )

    return {"Implementation guideline": impl_guideline}
