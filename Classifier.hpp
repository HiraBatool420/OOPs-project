#pragma once
#include <vector>
#include <string>

// ─── Abstract Base ───────────────────────────────────────────
class Classifier {
public:
    virtual void train(const std::vector<std::vector<double>>& X,
                       const std::vector<int>& y) = 0;
    virtual int predict(const std::vector<double>& features) = 0;
    virtual double evaluate(const std::vector<std::vector<double>>& Xtest,
                            const std::vector<int>& ytest) = 0;
    virtual ~Classifier() = default;
};

// ─── KNN Classifier ─────────────────────────────────────────
class KNNClassifier : public Classifier {
private:
    int k;
    std::vector<std::vector<double>> trainX;
    std::vector<int> trainY;

    double euclideanDistance(const std::vector<double>& a,
                             const std::vector<double>& b) const;
public:
    KNNClassifier(int kVal = 3) : k(kVal) {}

    void train(const std::vector<std::vector<double>>& X,
               const std::vector<int>& y) override;

    int predict(const std::vector<double>& features) override;

    double evaluate(const std::vector<std::vector<double>>& Xtest,
                    const std::vector<int>& ytest) override;

    void setK(int kVal) { k = kVal; }
    int getK() const { return k; }
};
