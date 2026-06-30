#include "Classifier.hpp"
#include <cmath>
#include <algorithm>
#include <map>
#include <stdexcept>

// ─────────────────────────────────────────────────────────────
//  Private: Euclidean Distance between two feature vectors
// ─────────────────────────────────────────────────────────────
double KNNClassifier::euclideanDistance(const std::vector<double>& a,
                                         const std::vector<double>& b) const {
    if (a.size() != b.size())
        throw std::invalid_argument("Feature vector size mismatch!");

    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += (a[i] - b[i]) * (a[i] - b[i]);

    return std::sqrt(sum);
}

// ─────────────────────────────────────────────────────────────
//  train(): just store training data (lazy learning)
// ─────────────────────────────────────────────────────────────
void KNNClassifier::train(const std::vector<std::vector<double>>& X,
                           const std::vector<int>& y) {
    if (X.empty() || y.empty())
        throw std::invalid_argument("Training data cannot be empty!");
    if (X.size() != y.size())
        throw std::invalid_argument("X and y size mismatch!");

    trainX = X;
    trainY = y;
}

// ─────────────────────────────────────────────────────────────
//  predict(): find K nearest neighbors → majority vote
// ─────────────────────────────────────────────────────────────
int KNNClassifier::predict(const std::vector<double>& features) {
    if (trainX.empty())
        throw std::runtime_error("Model not trained yet! Call train() first.");

    // Step 1: compute distance from features to every training sample
    std::vector<std::pair<double, int>> distances;
    distances.reserve(trainX.size());

    for (size_t i = 0; i < trainX.size(); ++i) {
        double d = euclideanDistance(features, trainX[i]);
        distances.push_back({d, trainY[i]});
    }

    // Step 2: sort by distance ascending
    std::sort(distances.begin(), distances.end(),
              [](const std::pair<double,int>& a,
                 const std::pair<double,int>& b) {
                  return a.first < b.first;
              });

    // Step 3: take top-K neighbors and vote
    std::map<int, int> votes;
    for (int i = 0; i < k && i < (int)distances.size(); ++i)
        votes[distances[i].second]++;

    // Step 4: return label with highest vote count
    int bestLabel = -1, bestCount = -1;
    for (auto& pair : votes) {
        if (pair.second > bestCount) {
            bestCount = pair.second;
            bestLabel = pair.first;
        }
    }

    return bestLabel;
}

// ─────────────────────────────────────────────────────────────
//  evaluate(): accuracy on test set
// ─────────────────────────────────────────────────────────────
double KNNClassifier::evaluate(const std::vector<std::vector<double>>& Xtest,
                                const std::vector<int>& ytest) {
    if (Xtest.size() != ytest.size())
        throw std::invalid_argument("Test X and y size mismatch!");

    int correct = 0;
    for (size_t i = 0; i < Xtest.size(); ++i) {
        int predicted = predict(Xtest[i]);
        if (predicted == ytest[i])
            correct++;
    }

    return (double)correct / (double)Xtest.size() * 100.0;  // returns %
}