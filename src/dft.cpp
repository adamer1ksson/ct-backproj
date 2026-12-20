#include <Eigen/Dense>
#include <cmath>
#include <numbers>

using namespace std::complex_literals;
;
namespace dft {
    [[nodiscard]] Eigen::MatrixXcd transform(const Eigen::MatrixXcd& matrix) {
        long N = matrix.rows();
        std::complex<double> omega = std::exp(-2.0i*std::numbers::pi/static_cast<double>(N));
        Eigen::MatrixXcd dft_matrix = Eigen::MatrixXcd::NullaryExpr(
            N, N,
            [&](Eigen::Index i, Eigen::Index j) {
                return static_cast<std::complex<double>>(
                    std::pow(omega, static_cast<double>(i*j % N))
                );
            }
        );
        return dft_matrix * matrix;
    }

    [[nodiscard]] Eigen::MatrixXcd inverse(const Eigen::MatrixXcd& matrix) {
        long N = matrix.rows();
        std::complex<double> omega = std::exp(2.0i*std::numbers::pi/static_cast<double>(N));
        Eigen::MatrixXcd inverse_dft_matrix = Eigen::MatrixXcd::NullaryExpr(
            N, N,
            [&](Eigen::Index i, Eigen::Index j) {
                return static_cast<std::complex<double>>(
                    std::pow(omega, static_cast<double>(i*j % N)) / static_cast<double>(N)
                );
            }
        );
        return inverse_dft_matrix * matrix;
    }
}
