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

Eigen::MatrixXd fanToParallel(const Eigen::MatrixXd& fan_sinogram, double source_radius, double source_to_detector_dist, double pixel_pitch) {
    int N_u = fan_sinogram.rows();
    int M_beta = fan_sinogram.cols();
    double delta_beta = 2*std::numbers::pi / M_beta;
    double u_max = (static_cast<double>(N_u) - 1.0)*pixel_pitch / 2.0;

    int N_t = std::round(N_u*1.25);
    int M_theta = M_beta / 2;
    double t_max = (source_radius * u_max) / std::sqrt(std::pow(source_to_detector_dist, 2) + std::pow(u_max, 2));
    double delta_t = 2*t_max/(N_t-1);
    double delta_theta = std::numbers::pi / M_theta;

    auto u = [&](double t) { return source_to_detector_dist*t / std::sqrt( std::pow(source_radius, 2) - std::pow(t, 2));};
    auto beta = [&](double t, double theta) { 
        double val = (theta - std::asin(t/source_radius))/(2*std::numbers::pi);
        return (val - std::floor(val))*2*std::numbers::pi;
    };
    auto mod2pi = [](double angle) {
        double val = angle/(2*std::numbers::pi);
        return (val - std::floor(val))*2*std::numbers::pi;
    };
        
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(N_u, M_theta);
    Eigen::MatrixXd parallel_sinogram = Eigen::MatrixXd::Zero(N_t, M_theta);
    for (int i = 0; i < N_u; i++) {
        double u = -u_max + i*pixel_pitch;
        double gamma = std::atan(u/source_to_detector_dist);
        for (int j = 0; j < M_theta; j++) {
            double theta = j*delta_theta;
            double beta = mod2pi(theta - gamma);

            double cont_index = beta/delta_beta;
            int low = static_cast<int>(std::floor(cont_index)) % M_beta;
            int high = (low + 1) % M_beta;
            double weight = cont_index - std::floor(cont_index);

            H(i, j) = (1-weight)*fan_sinogram(i, low) + weight*fan_sinogram(i, high);
        }
    }
    
    for (int i = 0; i < N_t; i++) {
        double t = -t_max + i*delta_t;
        double u_coord = u(t);

        double cont_index = (u_coord + u_max)/pixel_pitch;
        int low = static_cast<int>(std::floor(cont_index));
        int high = low + 1;
        if (low < 0 || high >= N_u) {
            continue;
        }

        double weight = cont_index - std::floor(cont_index);
        parallel_sinogram.row(i) = (1.0-weight)*H.row(low) + weight*H.row(high);
    }
    return parallel_sinogram;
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

    auto app = FilteredBackProjection(sinogram, theta.array(), x_dim, y_dim);

    std::cout << "Reconstruct image" << std::endl;
    TICK;
    Eigen::MatrixXd image = app.reconstruct();
    TOCK;
    std::cout << "Done" << std::endl;

    savePGM(image, "build/out.pgm");
    std::system("open build/out.pgm");

    return 0;
}
