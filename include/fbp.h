#pragma once
#include <Eigen/Dense>

class FilteredBackProjection {
    public:
        FilteredBackProjection(const Eigen::MatrixXcd& sinogram, const Eigen::ArrayXcd& theta, int x_dim, int y_dim); 

    private:
        Eigen::MatrixXcd filteredProjection(Eigen::MatrixXcd& sinogram);
        Eigen::MatrixXcd sinogram;
        Eigen::ArrayXcd theta;
        Eigen::ArrayXcd cosTheta;
        Eigen::ArrayXcd sinTheta;
        Eigen::MatrixXcd filteredProjectionMatrix;
        int x_dim;
        int y_dim;
        int N;
        int M;

};
