# Rules

- Default models are `Deepseek-V4.1-Flash-1013(Medium)`(Using $DEEPSEEK_API_KEY) and `Gemini-4-Hydrogen(Medium)` (through `agy`)

- Default agents are `MLEvolve` and `ML-Master`

- The project home directory is `pxie1:/data3/yufan/SwiftMLE`. All contents must be stored there, except experimental results, which also require a local copy.

- All experiments must be done on single GPU (either A100 or A10)

    - A10 should be applied using `kubectl` on Nautilus with strictly `16` CPU cores.

    - All experiments should be done in container `downeyflyfan/downeyflyfan-default-docker:latest`.

- Each experiment must contain exactly 50 nodes, including buggy nodes. 

- Must continuously monitor the A100 on `pxie1` throughout every experiment to detect whether anyone else is using it.

- For fair comparison, every GPU used in an experiment must be 100% available and exclusive (never shared with other users or other tasks).

- Direct replies to the user in conversations for this project must be within 100 words.

- Never use hyphenated or underscored internal labels (such as pod, job, or cell identifiers) in conversation replies; use plain human-readable names.

- Never leave an acquired GPU idle; enforce automatic stall detection to advance to the next task or release the GPU.

- Runs must be real executions rather than replays, unless explicitly explained.

- All images must be pdf format

- Configs for both agents must follow `./Agent/ML-Master/utils/ML-Master_config.yaml` and `./Agent/MLEvolve/config/MLEvolve_config.yaml`

- Default value for `packaging_eligible` in Scheduler is `True`

- Changes made in submodules of this repo should be seperately pushed to their corresponding repos

- Always push to the `main` branch.

- Target Metric for entire repo: Area of the Metic-Time Graph; Final Metric

# Tasks

- Vision: petfinder-pawpularity-score, cassava-leaf-disease-classification, uw-madison-gi-tract-image-segmentation

- Audio: seti-breakthrough-listen, freesound-audio-tagging-2019

- NLP: google-quest-challenge, chaii-hindi-and-tamil-question-answering, detecting-insults-in-social-commentary

# Results

- Reserve logs, trace for every experiment and save them to local records folder

- Once 1 experiment is done, draw 1 pdf image (`[Task_Name]_[Hardware_Name]_[Agent_Name]_[Model_Name]_[Method]_[Date:Time]`), 
where `Method` can only be `SwiftMLE` or `Baseline`(which doens't use our plugins)

Above is a gantt chart[Nodes in order - Time(in min)], where blue represents successful node, red means buggy nodes, gray means queued nodes;

Below is a Metric-Node Graph. Only improvement is shown on this graph, 
which means the graph is monotonic(Either non-decreasing or non-increasing depending on what metric is)

Both line chart(Blue) and data point(Red) should be demonstrated in the below graph.

Title of above graph should be `Gantt Chart for [Task_Name]_[Hardware_Name]_[Agent_Name]_[Model_Name]_[Method]`

Title of the below graph should be `Metric-Node Graph (Best [Metric]:[Value])`, 
where `[Metric]` is the metric used in this task; `[Value]` is the value of the best metric in this experiment
