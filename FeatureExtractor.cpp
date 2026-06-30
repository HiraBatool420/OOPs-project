#include "FeatureExtractor.hpp"
#include <cmath>
#include <numeric>
#include <stdexcept>

// ─────────────────────────────────────────────────────────────
//  MAV — Mean Absolute Value
//  Most commonly used EMG feature
// ─────────────────────────────────────────────────────────────
double FeatureExtractor::meanAbsoluteValue(const std::vector<double>& seg) {
    if (seg.empty()) return 0.0;
    double sum = 0.0;
    for (double v : seg) sum += std::fabs(v);
    return sum / seg.size();
}

// ─────────────────────────────────────────────────────────────
//  RMS — Root Mean Square
//  Represents signal power
// ─────────────────────────────────────────────────────────────
double FeatureExtractor::rootMeanSquare(const std::vector<double>& seg) {
    if (seg.empty()) return 0.0;
    double sum = 0.0;
    for (double v : seg) sum += v * v;
    return std::sqrt(sum / seg.size());
}

// ─────────────────────────────────────────────────────────────
//  WL — Waveform Length
//  Measures signal complexity / cumulative length
// ─────────────────────────────────────────────────────────────
double FeatureExtractor::waveformLength(const std::vector<double>& seg) {
    if (seg.size() < 2) return 0.0;
    double len = 0.0;
    for (size_t i = 1; i < seg.size(); ++i)
        len += std::fabs(seg[i] - seg[i - 1]);
    return len;
}

// ─────────────────────────────────────────────────────────────
//  ZC — Zero Crossings
//  Counts how many times signal crosses zero
//  thresh avoids counting noise crossings
// ─────────────────────────────────────────────────────────────
double FeatureExtractor::zeroCrossings(const std::vector<double>& seg,
                                        double thresh) {
    if (seg.size() < 2) return 0.0;
    int count = 0;
    for (size_t i = 1; i < seg.size(); ++i) {
        bool signChange = (seg[i - 1] > 0 && seg[i] < 0) ||
                          (seg[i - 1] < 0 && seg[i] > 0);
        bool aboveThresh = std::fabs(seg[i] - seg[i - 1]) >= thresh;
        if (signChange && aboveThresh) count++;
    }
    return (double)count;
}

// ─────────────────────────────────────────────────────────────
//  SSC — Slope Sign Changes
//  Counts direction changes in slope
// ─────────────────────────────────────────────────────────────
double FeatureExtractor::slopeSignChanges(const std::vector<double>& seg,
                                           double thresh) {
    if (seg.size() < 3) return 0.0;
    int count = 0;
    for (size_t i = 1; i + 1 < seg.size(); ++i) {
        double diff1 = seg[i] - seg[i - 1];
        double diff2 = seg[i + 1] - seg[i];
        bool slopeChange = (diff1 > 0 && diff2 < 0) ||
                           (diff1 < 0 && diff2 > 0);
        bool aboveThresh = std::fabs(diff1) >= thresh ||
                           std::fabs(diff2) >= thresh;
        if (slopeChange && aboveThresh) count++;
    }
    return (double)count;
}

// ─────────────────────────────────────────────────────────────
//  WAMP — Willison Amplitude
//  Counts how often signal change exceeds threshold
// ─────────────────────────────────────────────────────────────
double FeatureExtractor::willisonAmplitude(const std::vector<double>& seg,
                                            double thresh) {
    if (seg.size() < 2) return 0.0;
    int count = 0;
    for (size_t i = 1; i < seg.size(); ++i)
        if (std::fabs(seg[i] - seg[i - 1]) >= thresh) count++;
    return (double)count;
}

// ─────────────────────────────────────────────────────────────
//  VAR — Variance
//  Spread of signal around its mean
// ─────────────────────────────────────────────────────────────
double FeatureExtractor::variance(const std::vector<double>& seg) {
    if (seg.size() < 2) return 0.0;
    double mean = 0.0;
    for (double v : seg) mean += v;
    mean /= seg.size();

    double var = 0.0;
    for (double v : seg) var += (v - mean) * (v - mean);
    return var / (seg.size() - 1);
}

// ─────────────────────────────────────────────────────────────
//  IEMG — Integrated EMG
//  Sum of absolute values (similar to MAV but not averaged)
// ─────────────────────────────────────────────────────────────
double FeatureExtractor::integralEMG(const std::vector<double>& seg) {
    if (seg.empty()) return 0.0;
    double sum = 0.0;
    for (double v : seg) sum += std::fabs(v);
    return sum;
}

// ─────────────────────────────────────────────────────────────
//  extractFeatureVector()
//  Combines ALL features into one vector → fed to KNN
// ─────────────────────────────────────────────────────────────
std::vector<double> FeatureExtractor::extractFeatureVector(
        const std::vector<double>& seg) {

    return {
        meanAbsoluteValue(seg),           // feature 0
        rootMeanSquare(seg),              // feature 1
        waveformLength(seg),              // feature 2
        zeroCrossings(seg, 0.01),         // feature 3
        slopeSignChanges(seg, 0.01),      // feature 4
        willisonAmplitude(seg, 0.01),     // feature 5
        variance(seg),                    // feature 6
        integralEMG(seg)                  // feature 7
    };
}