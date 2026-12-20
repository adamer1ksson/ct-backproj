#pragma once
#include <Eigen/Dense>

namespace dft {
    [[nodiscard]] Eigen::MatrixXcd transform(const Eigen::MatrixXcd& matrix); 
    [[nodiscard]] Eigen::MatrixXcd inverse(const Eigen::MatrixXcd& matrix); 
}
