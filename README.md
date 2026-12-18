# Human Activity Recognition with WISDM

Can a model recognize an everyday activity from five seconds of motion data from a person it has never seen? This project compares a 1D CNN, a residual temporal convolutional network (TCN), and a lightweight SensorLLM-inspired model. [Project notebook](project.ipynb)

## Data and evaluation

WISDM contains smartphone and smartwatch recordings from 51 participants. The main comparison uses smartwatch accelerometer and gyroscope data. Each input is a non-overlapping five-second window with 100 time steps at 20 Hz and six sensor channels. We fit normalization on training data and keep each person in exactly one split. [WISDM dataset](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)

| Split | Participants | Watch windows |
| --- | ---: | ---: |
| Training | 35 | 21,628 |
| Validation | 8 | 5,027 |
| Held-out test | 8 | 5,040 |

The original benchmark has 18 activity labels. For the 15-activity task, we pick the top original prediction and map four food labels to **Eating**. **Drinking** stays separate. The notebook compares this rule with summing the food probabilities and with training directly on 15 labels.

## Results

Scores are mean macro F1 across three training seeds. Macro F1 gives each activity equal weight.

| Model | Validation, 18 activities | Test, 18 activities | Validation, 15 activities | Test, 15 activities |
| --- | ---: | ---: | ---: | ---: |
| 1D CNN | **0.7108** | **0.6352** | **0.7933** | **0.6910** |
| Residual TCN | 0.6755 | 0.6233 | 0.7632 | 0.6872 |
| SmolLM2 with alignment | 0.6720 | — | 0.7556 | — |
| SmolLM2 without alignment | 0.6645 | — | 0.7405 | — |
| Sensor-only control | 0.6946 | — | 0.7814 | — |

The CNN led on validation. The CNN and TCN were close on the held-out 15-activity task, which reuses the original test predictions with the grouping rule applied. The SensorLLM comparison used validation data. Alignment improved the SmolLM2 variant, while the sensor-only control scored higher on both validation tasks. [Original benchmark](results/v2/cnn_tcn_v2_run01/final_summary.csv) · [Grouped test results](results/everyday_activity_evaluation/test_summary.csv) · [SensorLLM comparison](results/sensorllm_experiment/sensor_only_control/validation_summary.csv)

## Paper experiments

The experiment numbers follow Section IV of the paper. Each numbered notebook includes the saved outputs for that experiment. The consolidated notebook uses the original result paths for its prediction audit. [Project notebook](project.ipynb)

| Experiment and paper section | Data | Prompts | Notebook | Results |
| --- | --- | --- | --- | --- |
| `exp01_sensor_selection` · IV-A Sensor Selection | [Phone and watch recordings](data/README.md#raw-recordings) | N/A | [Notebook](notebooks/exp01_sensor_selection.ipynb) | [Sensor screen and diagnostics](results/exp01_sensor_selection/) |
| `exp02_original_18_class` · IV-B Original 18-Class Task | [Watch window manifests](data/processed/) | N/A | [Notebook](notebooks/exp02_original_18_class.ipynb) | [CNN and TCN predictions, scores, and figures](results/exp02_original_18_class/) |
| `exp03_everyday_15_class` · IV-C Fifteen Everyday Activities | [Watch windows and 18-to-15 label map](data/processed/protocol.json) | N/A | [Notebook](notebooks/exp03_everyday_15_class.ipynb) | [Grouping comparisons and held-out results](results/exp03_everyday_15_class/) |
| `exp04_hyperparameter_tuning` · IV-D Hyperparameter Tuning | [Watch development windows](data/README.md#processed-windows) | N/A | [Notebook](notebooks/exp04_hyperparameter_tuning.ipynb) | [Tuning screen and confirmation runs](results/exp04_hyperparameter_tuning/) |
| `exp05_sensor_language_alignment` · IV-E SensorLLM and Ablation Results | [Watch development windows](data/README.md#processed-windows) | [Alignment template and descriptions](prompts/exp05_sensor_language_alignment.txt) | [Notebook](notebooks/exp05_sensor_language_alignment.ipynb) | [Aligned, unaligned, and sensor-only results](results/exp05_sensor_language_alignment/) |

The repository also includes the reusable [preprocessing](src/preprocessing.py), [model](src/models.py), and [evaluation](src/evaluation.py) code, along with the [presentation](documentation/presentation.pptx).

## Run the notebook

Use Python 3.11. From the repository root, install the dependencies and start Jupyter.

```powershell
python -m pip install -r requirements.txt
python -m notebook
```

Open [project.ipynb](project.ipynb) and run all cells with the default settings. The notebook includes the saved tables and plots and can rebuild them from embedded results. This mode needs no GPU or dataset download.

To verify the results against the saved predictions, set `REBUILD_FROM_SAVED_PREDICTIONS = True` in the setup cell and run all cells from the repository root. The notebook matches the predictions to the expected windows and checks the confusion counts.

## Optional retraining

Place the raw WISDM `watch` and `phone` folders under `data/raw/`. In the notebook, choose a `TRAIN_EXPERIMENT` and enable `REBUILD_WINDOWS` as described in Section 8. CNN and TCN training use TensorFlow/Keras. The tuning runs use Keras with the PyTorch backend.

For SensorLLM retraining, install PyTorch and Transformers and place the pinned SmolLM2 checkpoint files under `results/sensorllm_experiment/pretrained/`. [SensorLLM paper](https://aclanthology.org/2025.emnlp-main.19/) · [SmolLM2 checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
