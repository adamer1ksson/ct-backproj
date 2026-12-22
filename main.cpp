#include <Eigen/Dense>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <cstdlib>

#include "./include/base.h"
#include "./include/dft.h"
#include "./include/fbp.h"

#include "./src/dft.cpp"
#include "./src/fbp.cpp"

// This following function was written by AI
void savePGM(const Eigen::MatrixXd& mat, const std::string& path) {
    double mn = mat.minCoeff(), mx = mat.maxCoeff();
    std::ofstream f(path, std::ios::binary);
    f << "P5\n" << mat.cols() << " " << mat.rows() << "\n255\n";
    for (int r = 0; r < mat.rows(); ++r)
        for (int c = 0; c < mat.cols(); ++c) {
            unsigned char v = static_cast<unsigned char>(255.0 * (mat(r, c) - mn) / (mx - mn));
            f.put(v);
        }
}

Eigen::MatrixXd loadCSVAsMatrix(std::string filePath, int rows, int cols) {
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(rows, cols);
    std::ifstream file(filePath);
    std::string row;
    int i = 0;
    while (std::getline(file, row) && i < rows) {
        std::stringstream ss(row);
        std::string el;
        int j = 0;
        while (std::getline(ss, el, ',') && j < cols) {
            matrix(i,j) = std::stod(el);
            j++;
        }     
        i++;
    }
    return matrix;
}

int main() {
    int x_dim = 400;
    int y_dim = 400;
    int len_theta = 50*x_dim; 

    std::string sinogram_file = "data/sinogram.csv";
    std::string theta_file = "data/theta.csv";
    Eigen::MatrixXd sinogram = loadCSVAsMatrix(sinogram_file, x_dim, len_theta);
    Eigen::MatrixXd theta = loadCSVAsMatrix(theta_file, len_theta, 1);

    std::cout << "Create filtered projection" << std::endl;

    TICK;
    auto app = FilteredBackProjection(sinogram, theta.array(), x_dim, y_dim);
    TOCK;

    std::cout << "Reconstruct image" << std::endl;
    Eigen::MatrixXd image = app.reconstruct();
    std::cout << "Done" << std::endl;

    savePGM(image, "build/out.pgm");
    std::system("open build/out.pgm");

    return 0;
}
