#include "../include/fbp.h"
#include <Eigen/Dense>

FilteredBackProjection::FilteredBackProjection(const Eigen::MatrixXcd& sinogram, const Eigen::ArrayXcd& theta, int x_dim, int y_dim)
    : sinogram(sinogram), theta(theta), x_dim(x_dim), y_dim(y_dim) {
    cosTheta = Eigen::cos(theta);
    sinTheta = Eigen::sin(theta);
    N = sinogram.rows();
    M = sinogram.cols();
}
