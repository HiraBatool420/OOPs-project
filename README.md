# EMG Gesture Classification System

A Qt-based desktop GUI application for classifying hand gestures from 8-channel EMG (electromyography) signal data using a K-Nearest Neighbors (KNN) classifier.

## Overview

This application loads raw EMG sensor data, segments it into time windows, extracts time-domain features from each window, trains a KNN classifier, and predicts gesture classes. It provides a simple Qt Widgets interface for loading data, training, and viewing predictions.

## Features

- **Load EMG data** from tab-separated `.txt` files (8 channels + label column)
- **Windowed segmentation** of raw signal (window size 200 samples, step 50)
- **Feature extraction** per channel using 8 classic EMG features
- **Normalization** of features to [0, 1] range
- **Class balancing** (capped samples per class) and dataset shuffling
- **KNN classifier** (k=3) with train/test split (80/20) and accuracy evaluation
- **Prediction demo** on a test sample with feature vector display

## Project Structure

| File | Description |
|------|-------------|
| `main_gui.cpp` | Application entry point, launches `MainWindow` |
| `mainwindow.h` / `mainwindow.cpp` | Main GUI window: file loading, preprocessing, training, and prediction logic |
| `Classifier.hpp` | Abstract `Classifier` interface and `KNNClassifier` class declaration |
| `KNNClassifier.cpp` | KNN implementation: Euclidean distance, majority-vote prediction, accuracy evaluation |
| `FeatureExtractor.hpp` / `FeatureExtractor.cpp` | Extracts 8 time-domain features per signal segment |
| `emg_gui.exe` | Prebuilt Windows executable |

## Extracted Features

For each EMG window/channel, the following 8 features are computed:

1. **MAV** – Mean Absolute Value
2. **RMS** – Root Mean Square
3. **WL** – Waveform Length
4. **ZC** – Zero Crossings
5. **SSC** – Slope Sign Changes
6. **WAMP** – Willison Amplitude
7. **VAR** – Variance
8. **IEMG** – Integrated EMG

With 8 EMG channels × 8 features each, every window produces a **64-dimensional feature vector**.

## Data Format

Input `.txt` files are tab-separated with a header row, followed by:
- Columns 2–9: 8 EMG channel readings
- Column 10: gesture label (integer class)

## Workflow

1. **Load File** – Reads raw channel data and labels from the input file.
2. **Train Model**:
   - Segments data into overlapping windows
   - Extracts 64-feature vectors per window
   - Normalizes features
   - Balances classes (max 500 samples/class)
   - Shuffles and splits into train/test (80/20)
   - Trains KNN (k=3) and reports test accuracy
3. **Predict** – Runs prediction on a sample test instance and displays the predicted vs. actual class along with a partial feature vector.

## Requirements

- Qt 5/6 (Widgets module)
- C++11 or later compiler

## Building

```bash
qmake project.pro
make
```

(or open/build via Qt Creator using `main_gui.cpp` as the entry point)

## Usage

1. Run the application (`emg_gui.exe` or built binary).
2. Click **Load EMG File...** and select a `.txt` data file.
3. Click **Train Model** to preprocess data and train the KNN classifier.
4. Click **Predict Sample Gesture** to test the model on a sample and view results.
