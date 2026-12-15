#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <memory>
#include <limits>
#include <utility>
#include <stdexcept>
#include <Eigen/Dense>
#include <cmath>
#include <cassert>
#include <random>

struct Node {
    //prediction parameters(if leaf condition is not satisfied)
    double threshold = 0.0;       // split at x
    double prediction = 0.0;      // mean of Y/ most occuring Y
    double impurity = 0.0;        // mse/gini/entropy of the node
    int n_samples = 0;            // number of observations
    int depth = 0;                // depth. assuming root node is 0.
    int feature_index = -1;       // which feature it splits based on

    //offspring pointers
    std::unique_ptr<Node> left = nullptr;
    std::unique_ptr<Node> right = nullptr;

    bool is_leaf() const {
        return left == nullptr && right == nullptr;
    }//if leaf or not
};

double variance(const Eigen::Ref<const Eigen::VectorXd>& y) {
    if (y.size() <= 1) return 0.0;
    double mean = y.mean();
    return (y.array() - mean).square().mean();
}//variance function

enum class Criterion {
    Gini,
    Entropy
};

double gini_index(const Eigen::Ref<const Eigen::VectorXd>& y) {
    const Eigen::Index n = y.size();
    if (n <= 1) return 0.0;
    Eigen::VectorXd y1 = y;
    std::sort(y1.begin(), y1.end());//sort for easier compute
    double s = 0.0;//sum of squares of number of elements
    int c = 1;//number of elements of a type
    for (int i = 1; i <= n; ++i) {
        if (i < n && y1[i] == y1[i - 1]) {
            ++c;
        } else {
            s += static_cast<double>(c * c);
            c = 1;
        }
    }
    const double n_d = static_cast<double>(n);
    return 1.0 - (s / (n_d * n_d));
}

double entropy(const Eigen::Ref<const Eigen::VectorXd>& y) {
    const Eigen::Index n = y.size();
    if (n <= 1) return 0.0;
    Eigen::VectorXd y1 = y;
    std::sort(y1.begin(), y1.end());//sort out array
    double s = 0.0;//sum of (number of elements*log2(number of elements))
    int c = 1;
    for (int i = 1; i <= n; ++i) {
        if (i < n && y1[i] == y1[i - 1]) {
            ++c;
        } else {
            const double cd = static_cast<double>(c);
            s += cd * std::log2(cd);
            c = 1;
        }
    }
    const double n_d = static_cast<double>(n);
    return std::log2(n_d) - (s / n_d);
}

double weighted_mse(const Eigen::Ref<const Eigen::VectorXd>& left_y, const Eigen::Ref<const Eigen::VectorXd>& right_y) {
    double n1 = static_cast<double>(left_y.size());
    double n2 = static_cast<double>(right_y.size());
    
    return (n1 * variance(left_y) + n2 * variance(right_y)) / (n1 + n2);
}//calculates weighted mse- takes in two vectors, ad returns weighted mse

double weighted_impurity(const Eigen::Ref<const Eigen::VectorXd>& left_y,
                         const Eigen::Ref<const Eigen::VectorXd>& right_y,
                         Criterion criterion) {
    double n1 = static_cast<double>(left_y.size());
    double n2 = static_cast<double>(right_y.size());
    double imp_left  = (criterion == Criterion::Gini) ? gini_index(left_y)  : entropy(left_y);
    double imp_right = (criterion == Criterion::Gini) ? gini_index(right_y) : entropy(right_y);
    return (n1 * imp_left + n2 * imp_right) / (n1 + n2);
}

void sort_by_x(Eigen::VectorXd& X, Eigen::VectorXd& Y) {
    int n = static_cast<int>(X.size());
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return X[a] < X[b];
    });//using a lambda function to sort the indices
    Eigen::VectorXd X_sorted(n), Y_sorted(n);
    for (int i = 0; i < n; ++i) {
        X_sorted[i] = X[idx[i]];
        Y_sorted[i] = Y[idx[i]];
    }
    X = std::move(X_sorted);
    Y = std::move(Y_sorted);
}//sorts both X and Y based on X

std::pair<int, double> find_best_split_regression(const Eigen::VectorXd& X_sorted, const Eigen::VectorXd& Y_sorted) {
    //initialise
    int n = static_cast<int>(X_sorted.size());
    double best_mse = std::numeric_limits<double>::infinity();
    int best_idx = -1;

    for (int i = 0; i < n - 1; ++i) {
        if (X_sorted[i] == X_sorted[i + 1]) {
            continue;
        }//ignore if same x values
        int n1 = i + 1;
        int n2 = n - n1;
        auto left_y = Y_sorted.head(n1);
        auto right_y = Y_sorted.tail(n2);//copying them into two arrays- can be avoided?
        double current_mse = weighted_mse(left_y, right_y);
        if (current_mse < best_mse) {
            best_mse = current_mse;
            best_idx = i;
        }
    }
    return {best_idx, best_mse};
} //takes in two vectors and finds the best split

std::pair<int, double> find_best_split_classification(const Eigen::VectorXd& X_sorted,
                                           const Eigen::VectorXd& Y_sorted,
                                           Criterion criterion) {
    int n = static_cast<int>(X_sorted.size());
    double best_impurity = std::numeric_limits<double>::infinity();
    int best_idx = -1;

    for (int i = 0; i < n - 1; ++i) {
        if (X_sorted[i] == X_sorted[i + 1]) {
            continue;
        }
        int n1 = i + 1;
        int n2 = n - n1;
        auto left_y = Y_sorted.head(n1);
        auto right_y = Y_sorted.tail(n2);

        double current_imp = weighted_impurity(left_y, right_y, criterion);
        if (current_imp < best_impurity) {
            best_impurity = current_imp;
            best_idx = i;
        }
    }
    return {best_idx, best_impurity};
}//takes in two vectors and finds the best split based on Y values

double majority_class(const Eigen::Ref<const Eigen::VectorXd>& y) {
    const Eigen::Index n = y.size();
    if (n == 1) return y[0];
    Eigen::VectorXd y1 = y;
    std::sort(y1.begin(), y1.end());
    double best_label = y1[0];
    int best_count = 1;
    int current_count = 1;
    for (int i = 1; i <= n; ++i) {
        if (i < n && y1[i] == y1[i - 1]) {
            ++current_count;
        } else {
            if (current_count > best_count) {
                best_count = current_count;
                best_label = y1[i - 1];
            }
            current_count = 1;
        }
    }
    return best_label;
}//specific to classification- the actual predicted value is the one that occurs the most in that node

std::vector<int> feature_selector(int n_features, int used_features, std::mt19937& rng) {
    std::vector<int> features(n_features);
    std::iota(features.begin(), features.end(), 0);

    if (used_features > 0 && used_features < n_features) {
        std::shuffle(features.begin(), features.end(), rng);
        features.resize(used_features);
    }
    return features;
}   

std::pair<Eigen::MatrixXd, Eigen::VectorXd> bootstrap_sample(const Eigen::MatrixXd& X,
                                                             const Eigen::VectorXd& Y,
                                                             std::mt19937& rng) {
    const int n = static_cast<int>(X.rows());
    const int p = static_cast<int>(X.cols());

    std::uniform_int_distribution<int> dist(0, n - 1);

    Eigen::MatrixXd X_boot(n, p);
    Eigen::VectorXd Y_boot(n);

    for (int i = 0; i < n; ++i) {
        int idx = dist(rng);
        X_boot.row(i) = X.row(idx);
        Y_boot[i] = Y[idx];
    }
    return {X_boot, Y_boot};
}

class RegressionTree {
private:
    std::unique_ptr<Node> root;
    int min_samples_split;
    int max_depth;
    int max_features;
    std::mt19937 rng;

    std::unique_ptr<Node> build_tree(const Eigen::MatrixXd& X, const Eigen::VectorXd& Y, int depth = 0) {
        auto node = std::make_unique<Node>();
        node->n_samples = static_cast<int>(X.rows());
        node->depth = depth;
        node->prediction = Y.mean();
        node->impurity = variance(Y);

        if (node->n_samples < min_samples_split || depth >= max_depth || node->impurity == 0.0) {
            return node;
        }

        // Subsample candidate features at this split
        std::vector<int> features = feature_selector(static_cast<int>(X.cols()), max_features, rng);

        int best_feature = -1;
        double best_mse = std::numeric_limits<double>::infinity();
        double best_threshold = 0.0;

        for (int f : features) {
            Eigen::VectorXd col = X.col(f);
            Eigen::VectorXd y_copy = Y;

            sort_by_x(col, y_copy);
            auto [idx, mse] = find_best_split_regression(col, y_copy);

            if (idx != -1 && mse < best_mse) {
                best_mse = mse;
                best_feature = f;
                best_threshold = 0.5 * (col[idx] + col[idx + 1]);
            }
        }

        if (best_feature == -1) {
            return node;
        }

        node->feature_index = best_feature;
        node->threshold = best_threshold;

        std::vector<int> left_idx, right_idx;
        left_idx.reserve(node->n_samples);
        right_idx.reserve(node->n_samples);

        for (int i = 0; i < node->n_samples; ++i) {
            if (X(i, best_feature) <= best_threshold) {
                left_idx.push_back(i);
            } else {
                right_idx.push_back(i);
            }
        }

        Eigen::MatrixXd X_left(left_idx.size(), X.cols()), X_right(right_idx.size(), X.cols());
        Eigen::VectorXd Y_left(left_idx.size()), Y_right(right_idx.size());

        for (size_t i = 0; i < left_idx.size(); ++i) {
            X_left.row(i) = X.row(left_idx[i]);
            Y_left[i] = Y[left_idx[i]];
        }
        for (size_t i = 0; i < right_idx.size(); ++i) {
            X_right.row(i) = X.row(right_idx[i]);
            Y_right[i] = Y[right_idx[i]];
        }

        node->left = build_tree(X_left, Y_left, depth + 1);
        node->right = build_tree(X_right, Y_right, depth + 1);

        return node;
    }

    double predict_priv(const Node* node, const Eigen::Ref<const Eigen::RowVectorXd>& x) const {
        if (node->is_leaf()) {
            return node->prediction;
        }
        if (x[node->feature_index] <= node->threshold) {
            return predict_priv(node->left.get(), x);
        } else {
            return predict_priv(node->right.get(), x);
        }
    }

public:
    RegressionTree(int min_samples_split = 2,
                   int max_depth = 5,
                   int max_features = -1,
                   unsigned int seed = 42)
        : min_samples_split(min_samples_split),
          max_depth(max_depth),
          max_features(max_features),
          rng(seed) {}

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& Y) {
        if (X.rows() == 0 || X.cols() == 0 || X.rows() != Y.size()) {
            throw std::invalid_argument("X must be non-empty and X.rows() must match Y.size().");
        }
        root = build_tree(X, Y, 0);
    }

    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const {
        if (!root) {
            throw std::runtime_error("Model must be fitted before calling predict.");
        }
        Eigen::VectorXd preds(X.rows());
        for (int i = 0; i < X.rows(); ++i) {
            preds[i] = predict_priv(root.get(), X.row(i));
        }
        return preds;
    }
};

class ClassificationTree {
private:
    std::unique_ptr<Node> root;
    int min_samples_split;
    int max_depth;
    Criterion criterion;
    int max_features;
    std::mt19937 rng;

    std::unique_ptr<Node> build_tree(const Eigen::MatrixXd& X, const Eigen::VectorXd& Y, int depth = 0) {
        auto node = std::make_unique<Node>();
        node->n_samples = static_cast<int>(X.rows());
        node->depth = depth;
        node->prediction = majority_class(Y);
        node->impurity = (criterion == Criterion::Gini) ? gini_index(Y) : entropy(Y);

        if (node->n_samples < min_samples_split || depth >= max_depth || node->impurity == 0.0) {
            return node;
        }

        // Subsample candidate features at this split
        std::vector<int> features = feature_selector(static_cast<int>(X.cols()), max_features, rng);

        int best_feature = -1;
        double best_impurity = std::numeric_limits<double>::infinity();
        double best_threshold = 0.0;

        for (int f : features) {
            Eigen::VectorXd col = X.col(f);
            Eigen::VectorXd y_copy = Y;

            sort_by_x(col, y_copy);
            auto [idx, imp] = find_best_split_classification(col, y_copy, criterion);

            if (idx != -1 && imp < best_impurity) {
                best_impurity = imp;
                best_feature = f;
                best_threshold = 0.5 * (col[idx] + col[idx + 1]);
            }
        }

        if (best_feature == -1) {
            return node;
        }

        node->feature_index = best_feature;
        node->threshold = best_threshold;

        std::vector<int> left_idx, right_idx;
        left_idx.reserve(node->n_samples);
        right_idx.reserve(node->n_samples);

        for (int i = 0; i < node->n_samples; ++i) {
            if (X(i, best_feature) <= best_threshold) {
                left_idx.push_back(i);
            } else {
                right_idx.push_back(i);
            }
        }

        Eigen::MatrixXd X_left(left_idx.size(), X.cols()), X_right(right_idx.size(), X.cols());
        Eigen::VectorXd Y_left(left_idx.size()), Y_right(right_idx.size());

        for (size_t i = 0; i < left_idx.size(); ++i) {
            X_left.row(i) = X.row(left_idx[i]);
            Y_left[i] = Y[left_idx[i]];
        }
        for (size_t i = 0; i < right_idx.size(); ++i) {
            X_right.row(i) = X.row(right_idx[i]);
            Y_right[i] = Y[right_idx[i]];
        }

        node->left = build_tree(X_left, Y_left, depth + 1);
        node->right = build_tree(X_right, Y_right, depth + 1);

        return node;
    }

    double predict_priv(const Node* node, const Eigen::Ref<const Eigen::RowVectorXd>& x) const {
        if (node->is_leaf()) {
            return node->prediction;
        }
        if (x[node->feature_index] <= node->threshold) {
            return predict_priv(node->left.get(), x);
        } else {
            return predict_priv(node->right.get(), x);
        }
    }

public:
    ClassificationTree(int min_samples_split = 2,
                       int max_depth = 5,
                       Criterion criterion = Criterion::Gini,
                       int max_features = -1,
                       unsigned int seed = 42)
        : min_samples_split(min_samples_split),
          max_depth(max_depth),
          criterion(criterion),
          max_features(max_features),
          rng(seed) {}

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& Y) {
        if (X.rows() == 0 || X.cols() == 0 || X.rows() != Y.size()) {
            throw std::invalid_argument("X must be non-empty and X.rows() must match Y.size().");
        }
        root = build_tree(X, Y, 0);
    }

    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const {
        if (!root) {
            throw std::runtime_error("Model must be fitted before calling predict.");
        }
        Eigen::VectorXd preds(X.rows());
        for (int i = 0; i < X.rows(); ++i) {
            preds[i] = predict_priv(root.get(), X.row(i));
        }
        return preds;
    }
};

class RandomForestRegressor {
private:
    std::vector<RegressionTree> trees;
    int n_trees;
    int min_samples_split;
    int max_depth;
    int max_features;
    unsigned int seed;

public:
    RandomForestRegressor(int n_trees = 100,
                          int min_samples_split = 2,
                          int max_depth = 5,
                          int max_features = -1,
                          unsigned int seed = 42)
        : n_trees(n_trees),
          min_samples_split(min_samples_split),
          max_depth(max_depth),
          max_features(max_features),
          seed(seed) {}

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& Y) {
        if (X.rows() == 0 || X.cols() == 0 || X.rows() != Y.size()) {
            throw std::invalid_argument("X must be non-empty and X.rows() must match Y.size().");
        }

        // Standard default for regression: max(1, p / 3)
        int m = (max_features > 0) ? max_features : std::max(1, static_cast<int>(X.cols() / 3));

        trees.clear();
        trees.reserve(n_trees);
        std::mt19937 rng(seed);

        for (int t = 0; t < n_trees; ++t) {
            auto [X_boot, Y_boot] = bootstrap_sample(X, Y, rng);

            RegressionTree tree(min_samples_split, max_depth, m, rng());
            tree.fit(X_boot, Y_boot);
            trees.push_back(std::move(tree)); // std::move required because Node uses unique_ptr
        }
    }

    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const {
        if (trees.empty()) {
            throw std::runtime_error("RandomForestRegressor must be fitted before calling predict.");
        }

        Eigen::VectorXd preds = Eigen::VectorXd::Zero(X.rows());
        for (const auto& tree : trees) {
            preds += tree.predict(X);
        }
        return preds / static_cast<double>(trees.size());
    }
};

class RandomForestClassifier {
private:
    std::vector<ClassificationTree> trees;
    int n_trees;
    int min_samples_split;
    int max_depth;
    Criterion criterion;
    int max_features;
    unsigned int seed;

public:
    RandomForestClassifier(int n_trees = 100,
                           int min_samples_split = 2,
                           int max_depth = 5,
                           Criterion criterion = Criterion::Gini,
                           int max_features = -1,
                           unsigned int seed = 42)
        : n_trees(n_trees),
          min_samples_split(min_samples_split),
          max_depth(max_depth),
          criterion(criterion),
          max_features(max_features),
          seed(seed) {}

    void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& Y) {
        if (X.rows() == 0 || X.cols() == 0 || X.rows() != Y.size()) {
            throw std::invalid_argument("X must be non-empty and X.rows() must match Y.size().");
        }

        // Standard default for classification: max(1, sqrt(p))
        int m = (max_features > 0) ? max_features : std::max(1, static_cast<int>(std::sqrt(X.cols())));

        trees.clear();
        trees.reserve(n_trees);
        std::mt19937 rng(seed);

        for (int t = 0; t < n_trees; ++t) {
            auto [X_boot, Y_boot] = bootstrap_sample(X, Y, rng);

            ClassificationTree tree(min_samples_split, max_depth, criterion, m, rng());
            tree.fit(X_boot, Y_boot);
            trees.push_back(std::move(tree));
        }
    }

    Eigen::VectorXd predict(const Eigen::MatrixXd& X) const {
        if (trees.empty()) {
            throw std::runtime_error("RandomForestClassifier must be fitted before calling predict.");
        }

        const int n_samples = static_cast<int>(X.rows());
        const int num_trees = static_cast<int>(trees.size());

        // Store shape (num_trees x n_samples) so each sample's votes form a contiguous column
        Eigen::MatrixXd all_preds(num_trees, n_samples);
        for (int t = 0; t < num_trees; ++t) {
            all_preds.row(t) = trees[t].predict(X).transpose();
        }

        Eigen::VectorXd preds(n_samples);
        for (int i = 0; i < n_samples; ++i) {
            preds[i] = majority_class(all_preds.col(i)); // Zero-copy column view
        }
        return preds;
    }
};