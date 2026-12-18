# WISDM data access

## Raw recordings

Download the WISDM Smartphone and Smartwatch Activity and Biometrics Dataset and place its raw files under `data/raw/`, keeping the original file names and sensor folders. [UCI WISDM dataset](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)

```text
data/raw/
├── phone/
│   ├── accel/
│   └── gyro/
└── watch/
    ├── accel/
    └── gyro/
```

The raw recordings support the phone and watch comparison in experiment 01 and the optional training workflows. [WISDM activity key](activity_key.txt)

## Processed windows

The published manifests identify the exact smartwatch windows used in the analysis. They record participant IDs, window boundaries, and the original and grouped activity labels.

| Split | Participants | Watch windows | File |
| --- | ---: | ---: | --- |
| Training | 35 | 21,628 | [Training manifest](processed/train_windows.csv) |
| Validation | 8 | 5,027 | [Validation manifest](processed/validation_windows.csv) |
| Held-out test | 8 | 5,040 | [Test manifest](processed/test_windows.csv) |

The shared protocol records the participant assignments, sensor channel order, training-only normalization, and 18-to-15 activity mapping. [Evaluation protocol](processed/protocol.json) · [Preprocessing settings](processed/preprocessing_protocol.json) · [Original class mapping](processed/class_mapping.json)

To regenerate window arrays from the raw recordings, follow Section 8 of the project notebook and enable `REBUILD_WINDOWS` for the desired experiment. The reusable preprocessing code cleans and segments each recording, aligns accelerometer and gyroscope streams within each device, and builds non-overlapping 100-step windows. The numbered notebooks use the saved result summaries and confusion counts in [notebook_results.json](processed/notebook_results.json). [Project notebook](../project.ipynb#8-reproducing-the-analysis-and-training) · [Preprocessing code](../src/preprocessing.py)
