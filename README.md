# Urdu Lip Reading System for Urdu Huroof-e-Tehiji

## Project Overview
A deep learning-based Urdu lip-reading system designed to recognize Urdu alphabet characters from silent video sequences.

## Model Architecture
- 3D Convolutional Neural Network (3D-CNN)
- Bidirectional LSTM (BiLSTM)
- Temporal Attention

## Model Performance

Selected checkpoint: Epoch 48

| Metric | Result |
|---|---:|
| Validation Character Accuracy | 85.96% |
| Validation Viseme Accuracy | 88.66% |
| Test Character Accuracy | 87.28% |
| Test Viseme Accuracy | 87.55% |
| Test Loss | 1.0272 |
| Test Samples | 723 |
| Character Classes | 40 |
| Viseme Classes | 13 |

## Dataset
Dataset hosted on Kaggle:

https://www.kaggle.com/datasets/hasrat22/urdu-alphabet-dataset

The dataset and preprocessed data are not included because of their large size.

## Repository Structure

- `Interface/` — Web application and model implementation
- `models/` — Selected trained model checkpoint
- `config/` — Character and viseme mapping files
- `TEST_EVALUATION/` — Evaluation results
- `*.ipynb` — Research, preprocessing, and training notebooks
- `requirements.txt` — Python dependencies
- `.gitignore` — Excluded files and directories

## Installation

Clone the repository:

```bash
git clone https://github.com/AhmdHasn/Urdu-Lip-Reading-System-For-Urdu-Huroof-e-Tehiji.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

PyTorch may require a separate installation depending on your system and CUDA version.

## Important Configuration

The original Python files have been preserved without modification. They contain absolute paths from the original development computer.

Before running the application, update these paths manually on your computer.

### 1. Model checkpoint

In `Interface/app.py`, update `CHECKPOINT_PATH` to point to:

`models/urdu_lipreading_best.pth`

### 2. Dlib landmark predictor

Download `shape_predictor_68_face_landmarks.dat.bz2` from:

https://dlib.net/files/

Extract the file into the project root.

In `Interface/preprocessing.py`, update `PREDICTOR_PATH` to point to your local extracted file.

### 3. Dataset paths

Download the Kaggle dataset separately. Update dataset and preprocessing paths in your local environment as required.

## Running the Application

```bash
cd Interface
python app.py
```

Open the local address displayed in the terminal.

## Technologies
Python, PyTorch, OpenCV, Dlib, Flask, NumPy, 3D-CNN, BiLSTM, Temporal Attention.

## Notes
- The selected trained checkpoint is included.
- Large datasets and experimental model outputs are excluded.
- Uploaded test videos are excluded.
- Local paths must be configured before running.

## Author
Ahmed

Bachelor of Science in Computer Science