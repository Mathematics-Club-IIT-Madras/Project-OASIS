#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <memory>
#include <limits>
#include <utility>
#include <stdexcept>
#include <Eigen/Dense>
#include <cassert>

struct Node {
    //prediction parameters(if condition satisfies)
    double threshold = 0.0;       // Split boundary on X (meaningful for internal nodes)
    double prediction = 0.0;      // Mean of Y at this node (used if leaf)
    double mse = 0.0;             // Variance/MSE of Y inside this node before splitting
    int n_samples = 0;            // Number of observations that landed in this node
    int depth = 0;                // Level in the tree (0 = root)

    //offspring pointers
    std::unique_ptr<Node> left = nullptr;
    std::unique_ptr<Node> right = nullptr;

    bool is_leaf() const {
        return left == nullptr && right == nullptr;
    }
};

double variance(const Eigen::Ref<const Eigen::VectorXd>& y) {
    if (y.size() <= 1) return 0.0;
    double mean = y.mean();
    return (y.array() - mean).square().mean();
}//variance function

double weighted_mse(const Eigen::Ref<const Eigen::VectorXd>& left_y, const Eigen::Ref<const Eigen::VectorXd>& right_y) {
    double n1 = static_cast<double>(left_y.size());
    double n2 = static_cast<double>(right_y.size());
    
    return (n1 * variance(left_y) + n2 * variance(right_y)) / (n1 + n2);
}//calculates weighted mse- takes in two vectors, ad returns weighted mse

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

std::pair<int, double> find_best_split(const Eigen::VectorXd& X_sorted, const Eigen::VectorXd& Y_sorted) {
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
}


class RegressionTree1D {
private:
    std::unique_ptr<Node> root; //here root is a unique pointer to a datatype node (how exactly diff to a normal ptr?)
    int min_samples_split; // hyperparameter-minimum number of elements for a node to be considered a leaf
    int max_depth; // hyperparameter- maximum depth of a node for it to be considered a leaf - can be ignored?

    std::unique_ptr<Node> build_tree(Eigen::VectorXd X, Eigen::VectorXd Y, int depth = 0) {
        //fill in details of the node
        auto node = std::make_unique<Node>();
        node->n_samples = static_cast<int>(X.size());
        node->depth = depth;
        node->prediction = Y.mean();
        node->mse = (Y.array() - node->prediction).square().mean();

        //leaf condition
        if (node->n_samples < min_samples_split || depth >= max_depth || node->mse == 0.0) {
            return node; 
        }

        //if its not a leaf
        sort_by_x(X, Y);
        auto [best_idx, best_mse] = find_best_split(X, Y);

        //the case where only one X value exists and multiple Y values 
        if (best_idx == -1) {
            return node;
        }

        node->threshold = 0.5 * (X[best_idx] + X[best_idx + 1]);
        int n1 = best_idx + 1;
        int n2 = node->n_samples - n1;

        node->left = build_tree(X.head(n1), Y.head(n1), depth + 1); //node->left is a pointer, and so is the return type of build_tree
        node->right = build_tree(X.tail(n2), Y.tail(n2), depth + 1);

        return node;
    }

    double predict(const Node* node, double x) const {
        if (node->is_leaf()) {
            return node->prediction;
        }
        if (x <= node->threshold) {
            return predict(node->left.get(), x);
        } else {
            return predict(node->right.get(), x);
        }
    }

public:
    RegressionTree1D(int min_samples_split = 2, int max_depth = 5)
        : min_samples_split(min_samples_split), max_depth(max_depth) {}

    void fit(const Eigen::VectorXd& X, const Eigen::VectorXd& Y) {
        if (X.size() == 0 || X.size() != Y.size()) {
            throw std::invalid_argument("X and Y must be non-empty and of equal size.");
        }
        root = build_tree(X, Y, 0);
    }

    Eigen::VectorXd predict(const Eigen::VectorXd& X) const {
        if (!root) {
            throw std::runtime_error("Model must be fitted before calling predict.");
        }
        Eigen::VectorXd preds(X.size());
        for (int i = 0; i < X.size(); ++i) {
            preds[i] = predict(root.get(), X[i]);
        }
        return preds;
    }
};

//test program
int main() {
    Eigen::VectorXd X(8);
    Eigen::VectorXd Y(8);

    X << 0, 1, 2, 3, 4, 5, 6, 7;
    Y << 1, 1, 1, 1, 10, 10, 10, 10;

    RegressionTree1D tree(2, 5);
    tree.fit(X, Y);

    Eigen::VectorXd X_test(6);
    X_test << 0, 2, 3, 4, 6, 100;

    Eigen::VectorXd predictions = tree.predict(X_test);

    std::cout << "Predictions:\n";
    for (int i = 0; i < X_test.size(); ++i) {
        std::cout << "X = " << X_test[i]
                  << " -> Y = " << predictions[i] << "\n";
    }

    // Expected predictions
    assert(predictions[0] == 1);
    assert(predictions[1] == 1);
    assert(predictions[2] == 1);
    assert(predictions[3] == 10);
    assert(predictions[4] == 10);
    assert(predictions[5] == 10);

    std::cout << "All tests passed!\n";
}
