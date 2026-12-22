#include <Eigen/Dense>
#include <cmath>
#include <numbers>
#include <complex>

using namespace std::complex_literals;
;
namespace dft {
    [[nodiscard]] Eigen::MatrixXcd transform(const Eigen::MatrixXcd& matrix) {
        long N = matrix.rows();
        std::complex<double> omega = std::exp(-2.0i*std::numbers::pi/static_cast<double>(N));

        std::vector<std::complex<double>> lookup(N);
        for (int i = 0; i < N; i++) {
            lookup[i] = std::pow(omega, i);
        }

        Eigen::MatrixXcd dft_matrix = Eigen::MatrixXcd::NullaryExpr(
            N, N,
            [&](Eigen::Index i, Eigen::Index j) { return lookup[i*j % N]; }
        );
        return dft_matrix * matrix;
    }

    [[nodiscard]] Eigen::MatrixXcd inverse(const Eigen::MatrixXcd& matrix) {
        long N = matrix.rows();
        std::complex<double> omega = std::exp(2.0i*std::numbers::pi/static_cast<double>(N));
        
        std::vector<std::complex<double>> lookup(N);
        for (int i = 0; i < N; i++) {
            lookup[i] = std::pow(omega, i);
        }


        Eigen::MatrixXcd inverse_dft_matrix = Eigen::MatrixXcd::NullaryExpr(
            N, N,
            [&](Eigen::Index i, Eigen::Index j) {
                return static_cast<std::complex<double>>(
                    lookup[i*j % N] / static_cast<double>(N)
                );
            }
        );
        return inverse_dft_matrix * matrix;
    }
}
