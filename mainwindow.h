#pragma once
#include <QMainWindow>
#include <QPushButton>
#include <QLabel>
#include <QTextEdit>
#include <QString>
#include <vector>
#include <string>
#include "Classifier.hpp"
#include "FeatureExtractor.hpp"

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    MainWindow(QWidget *parent = nullptr);
    ~MainWindow();

private slots:
    void onLoadFile();
    void onTrainModel();
    void onPredict();

private:
    // UI Elements
    QPushButton *loadButton;
    QPushButton *trainButton;
    QPushButton *predictButton;
    QLabel      *fileLabel;
    QLabel      *statusLabel;
    QLabel      *predictionLabel;
    QTextEdit   *featureDisplay;

    // Backend logic (reusing your existing classes)
    KNNClassifier        *model;
    FeatureExtractor      fe;

    std::vector<std::vector<double>> allChannels;
    std::vector<int>                 rawLabels;
    std::vector<std::vector<double>> features;
    std::vector<int>                 segLabels;
    std::vector<std::vector<double>> trainX, testX;
    std::vector<int>                 trainY, testY;

    bool fileLoaded;
    bool modelTrained;

    QString loadedFilePath;

    // Helper functions (same logic as your console version)
    bool loadEMGFile(const std::string& path);
    void segmentAndExtract();
    void normalizeFeatures();
    void balanceDataset(int maxPerClass);
    void shuffleDataset();
};
