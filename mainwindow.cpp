#include "mainwindow.h"
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QWidget>
#include <QFileDialog>
#include <QMessageBox>
#include <QFont>
#include <fstream>
#include <sstream>
#include <map>
#include <numeric>
#include <random>
#include <algorithm>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent), model(nullptr), fileLoaded(false), modelTrained(false) {

    setWindowTitle("EMG Gesture Classification System");
    resize(500, 450);

    // ── Central widget + layout ──────────────────────────────
    QWidget *central = new QWidget(this);
    QVBoxLayout *layout = new QVBoxLayout(central);

    QFont titleFont("Arial", 14, QFont::Bold);
    QLabel *title = new QLabel("EMG-Based Gesture Classifier");
    title->setFont(titleFont);
    layout->addWidget(title);

    // ── Load file row ─────────────────────────────────────────
    QHBoxLayout *loadRow = new QHBoxLayout();
    loadButton = new QPushButton("Load EMG File...");
    fileLabel  = new QLabel("No file loaded");
    loadRow->addWidget(loadButton);
    loadRow->addWidget(fileLabel);
    layout->addLayout(loadRow);

    // ── Train button ──────────────────────────────────────────
    trainButton = new QPushButton("Train Model");
    layout->addWidget(trainButton);

    statusLabel = new QLabel("Status: Not trained");
    layout->addWidget(statusLabel);

    // ── Predict button ────────────────────────────────────────
    predictButton = new QPushButton("Predict Sample Gesture");
    layout->addWidget(predictButton);

    predictionLabel = new QLabel("Prediction: -");
    QFont predFont("Arial", 12, QFont::Bold);
    predictionLabel->setFont(predFont);
    layout->addWidget(predictionLabel);

    // ── Feature display ───────────────────────────────────────
    QLabel *featTitle = new QLabel("Feature Vector / Log:");
    layout->addWidget(featTitle);

    featureDisplay = new QTextEdit();
    featureDisplay->setReadOnly(true);
    layout->addWidget(featureDisplay);

    setCentralWidget(central);

    // ── Connect signals to slots ─────────────────────────────
    connect(loadButton,    &QPushButton::clicked, this, &MainWindow::onLoadFile);
    connect(trainButton,   &QPushButton::clicked, this, &MainWindow::onTrainModel);
    connect(predictButton, &QPushButton::clicked, this, &MainWindow::onPredict);
}

MainWindow::~MainWindow() {
    delete model;
}

// ─────────────────────────────────────────────────────────────
// Load EMG file (same parsing logic as your console version)
// ─────────────────────────────────────────────────────────────
bool MainWindow::loadEMGFile(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) return false;

    std::string line;
    std::getline(file, line); // skip header

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();

        std::stringstream ss(line);
        std::string token;
        std::vector<double> row;

        while (std::getline(ss, token, '\t')) {
            try { row.push_back(std::stod(token)); }
            catch (...) { row.push_back(0.0); }
        }

        if (row.size() < 10) continue;

        std::vector<double> channels(row.begin() + 1, row.begin() + 9);
        allChannels.push_back(channels);
        rawLabels.push_back((int)row[9]);
    }
    file.close();
    return true;
}

// ─────────────────────────────────────────────────────────────
// Segment into windows, extract 64 features per window
// ─────────────────────────────────────────────────────────────
void MainWindow::segmentAndExtract() {
    int windowSize = 200, step = 50;
    int total = (int)allChannels.size();

    for (int start = 0; start + windowSize <= total; start += step) {
        std::map<int,int> freq;
        for (int i = start; i < start + windowSize; ++i)
            freq[rawLabels[i]]++;

        int majorLabel = 0, maxCount = -1;
        for (auto& p : freq)
            if (p.second > maxCount) { maxCount = p.second; majorLabel = p.first; }

        std::vector<double> featureVec;
        for (int ch = 0; ch < 8; ++ch) {
            std::vector<double> seg(windowSize);
            for (int i = 0; i < windowSize; ++i)
                seg[i] = allChannels[start + i][ch];

            auto f = fe.extractFeatureVector(seg);
            for (double v : f) featureVec.push_back(v);
        }

        features.push_back(featureVec);
        segLabels.push_back(majorLabel);
    }
}

// ─────────────────────────────────────────────────────────────
// Normalize all feature columns to [0,1]
// ─────────────────────────────────────────────────────────────
void MainWindow::normalizeFeatures() {
    if (features.empty()) return;
    int numF = (int)features[0].size();
    for (int f = 0; f < numF; ++f) {
        double minVal = features[0][f], maxVal = features[0][f];
        for (auto& row : features) {
            minVal = std::min(minVal, row[f]);
            maxVal = std::max(maxVal, row[f]);
        }
        double range = maxVal - minVal;
        if (range == 0.0) continue;
        for (auto& row : features)
            row[f] = (row[f] - minVal) / range;
    }
}

// ─────────────────────────────────────────────────────────────
// Cap each class to maxPerClass samples (fixes imbalance)
// ─────────────────────────────────────────────────────────────
void MainWindow::balanceDataset(int maxPerClass) {
    std::map<int, int> classCount;
    std::vector<std::vector<double>> balX;
    std::vector<int> balY;

    for (size_t i = 0; i < features.size(); ++i) {
        if (classCount[segLabels[i]] < maxPerClass) {
            balX.push_back(features[i]);
            balY.push_back(segLabels[i]);
            classCount[segLabels[i]]++;
        }
    }
    features  = balX;
    segLabels = balY;
}

// ─────────────────────────────────────────────────────────────
// Shuffle dataset (keeps features/labels in sync)
// ─────────────────────────────────────────────────────────────
void MainWindow::shuffleDataset() {
    std::vector<int> idx(features.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), std::mt19937{42});

    std::vector<std::vector<double>> newX;
    std::vector<int> newY;
    for (int i : idx) {
        newX.push_back(features[i]);
        newY.push_back(segLabels[i]);
    }
    features  = newX;
    segLabels = newY;
}

// ─────────────────────────────────────────────────────────────
// SLOT: Load File button clicked
// ─────────────────────────────────────────────────────────────
void MainWindow::onLoadFile() {
    QString path = QFileDialog::getOpenFileName(this, "Open EMG Data File",
                                                  "", "Text Files (*.txt)");
    if (path.isEmpty()) return;

    // reset previous data
    allChannels.clear();
    rawLabels.clear();
    features.clear();
    segLabels.clear();
    fileLoaded = false;
    modelTrained = false;

    bool ok = loadEMGFile(path.toStdString());
    if (!ok) {
        QMessageBox::warning(this, "Error", "Could not load file.");
        return;
    }

    loadedFilePath = path;
    fileLabel->setText(QFileInfo(path).fileName());
    fileLoaded = true;

    featureDisplay->append("Loaded: " + path);
    featureDisplay->append(QString("Raw samples: %1").arg(allChannels.size()));
    statusLabel->setText("Status: File loaded, not trained");
}

// ─────────────────────────────────────────────────────────────
// SLOT: Train Model button clicked
// ─────────────────────────────────────────────────────────────
void MainWindow::onTrainModel() {
    if (!fileLoaded) {
        QMessageBox::warning(this, "Error", "Load a file first.");
        return;
    }

    features.clear();
    segLabels.clear();

    segmentAndExtract();
    normalizeFeatures();
    balanceDataset(500);
    shuffleDataset();

    int total    = (int)features.size();
    int trainEnd = (int)(total * 0.8);

    trainX.assign(features.begin(), features.begin() + trainEnd);
    trainY.assign(segLabels.begin(), segLabels.begin() + trainEnd);
    testX.assign(features.begin() + trainEnd, features.end());
    testY.assign(segLabels.begin() + trainEnd, segLabels.end());

    delete model;
    model = new KNNClassifier(3);
    model->train(trainX, trainY);

    double accuracy = model->evaluate(testX, testY);
    modelTrained = true;

    statusLabel->setText(QString("Status: Trained (Accuracy: %1%)")
                          .arg(accuracy, 0, 'f', 2));

    featureDisplay->append(QString("Windows: %1 | Train: %2 | Test: %3")
                            .arg(total).arg(trainX.size()).arg(testX.size()));
    featureDisplay->append(QString("Test Accuracy: %1%").arg(accuracy, 0, 'f', 2));
}

// ─────────────────────────────────────────────────────────────
// SLOT: Predict button clicked
// ─────────────────────────────────────────────────────────────
void MainWindow::onPredict() {
    if (!modelTrained) {
        QMessageBox::warning(this, "Error", "Train the model first.");
        return;
    }

    // predict on first test sample (demo)
    int predicted = model->predict(testX[0]);
    int actual    = testY[0];

    predictionLabel->setText(QString("Prediction: Class %1  (Actual: %2)")
                              .arg(predicted).arg(actual));

    featureDisplay->append("\n--- Feature Vector (first 8 of 64) ---");
    std::string names[] = {"MAV","RMS","WL","ZC","SSC","WAMP","VAR","IEMG"};
    for (int i = 0; i < 8; ++i)
        featureDisplay->append(QString::fromStdString(names[i]) +
                                " = " + QString::number(testX[0][i]));
}
