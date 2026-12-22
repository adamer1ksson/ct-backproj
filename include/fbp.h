#pragma once
#include <Eigen/Dense>

class FilteredBackProjection {
    public:
        FilteredBackProjection(const Eigen::MatrixXcd& sinogram, const Eigen::ArrayXd& theta, int x_dim, int y_dim); 
        [[nodiscard]] Eigen::MatrixXd reconstruct();
    private:
        Eigen::MatrixXd filteredProjection(const Eigen::MatrixXcd& sinogram);
        Eigen::MatrixXcd sinogram;
        Eigen::ArrayXd theta;
        Eigen::ArrayXd cosTheta;
        Eigen::ArrayXd sinTheta;
        Eigen::MatrixXd filteredProjectionMatrix;
        Eigen::MatrixXd image;
        int x_dim;
        int y_dim;
        int N;
        int M;
};
