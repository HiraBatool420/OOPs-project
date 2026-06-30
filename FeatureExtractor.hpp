#pragma once
#include <vector>

class FeatureExtractor {
public:
    double meanAbsoluteValue   (const std::vector<double>& seg);
    double rootMeanSquare      (const std::vector<double>& seg);
    double waveformLength      (const std::vector<double>& seg);
    double zeroCrossings       (const std::vector<double>& seg, double thresh = 0.0);
    double slopeSignChanges    (const std::vector<double>& seg, double thresh = 0.0);
    double willisonAmplitude   (const std::vector<double>& seg, double thresh = 0.01);
    double variance            (const std::vector<double>& seg);
    double integralEMG         (const std::vector<double>& seg);
    std::vector<double> extractFeatureVector(const std::vector<double>& seg);
};