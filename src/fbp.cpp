#include "../include/fbp.h"
#include "../include/dft.h"
#include <Eigen/Dense>
#include <numbers>

FilteredBackProjection::FilteredBackProjection(
    const Eigen::MatrixXcd& sinogram, const Eigen::ArrayXd& theta, int x_dim, int y_dim)
    : sinogram(sinogram), theta(theta), x_dim(x_dim), y_dim(y_dim) {
    cosTheta = Eigen::cos(theta);
    sinTheta = Eigen::sin(theta);
    N = sinogram.rows();
    M = sinogram.cols();
    filteredProjectionMatrix = filteredProjection(sinogram);
    image = Eigen::MatrixXd::Zero(x_dim, y_dim);
}

Eigen::MatrixXd FilteredBackProjection::filteredProjection(const Eigen::MatrixXcd& sinogram) {
    Eigen::MatrixXcd padded_sinogram = Eigen::MatrixXcd::Zero(2*N, M); 
    padded_sinogram.block(0, 0, N, M) = sinogram;
    Eigen::MatrixXcd padded_sinogram_ft = dft::transform(padded_sinogram);
    Eigen::MatrixXcd padded_filtered_sinogram_ft = Eigen::MatrixXcd::NullaryExpr(
        2*N,M,
        [&](Eigen::Index i, Eigen::Index j) {
            return padded_sinogram_ft(i, j) * static_cast<double>(std::min(
                i, 2*N-i  
            ))/static_cast<double>(2*N);
        }
    );
    return dft::inverse(padded_filtered_sinogram_ft).block(0,0,N,M).real();
}

[[nodiscard]] Eigen::MatrixXd FilteredBackProjection::reconstruct() {
    Eigen::ArrayXd row_indices = Eigen::ArrayXd::LinSpaced(x_dim, 0, x_dim - 1) - x_dim/2;
    Eigen::ArrayXd col_indices = Eigen::ArrayXd::LinSpaced(y_dim, 0, y_dim - 1) - y_dim/2;
    #pragma omp parallel for schedule(static)
    for (int col = 0; col < y_dim; col++) {
        for (int i = 0; i < M; i++) {
            double c = cosTheta[i];
            double s = sinTheta[i];
            int half_N = N/2;
            double val = col_indices[col]*c + static_cast<double>(half_N);
            for (int row = 0; row < x_dim; row++) {
                int t = static_cast<int>(std::round(val - row_indices[row]*s));
                t = std::clamp(t, 0, N-1);
                image(row, col) += filteredProjectionMatrix(t, i);
            }
        }
    }
    image = image * std::numbers::pi/M;
    return image;
}
