#include <Eigen/Dense>
#include <complex>
#include <iostream>

#include "./include/base.h"
#include "./include/dft.h"
#include "./src/dft.cpp"

int main() {
    int n = 400;
    int m = 20000;
    Eigen::MatrixXcd A = Eigen::MatrixXcd::Random(n,m);
    Eigen::MatrixXcd C = Eigen::MatrixXcd::Zero(n,m);
    TICK 
    C = dft::transform(A);
    TOCK
    return 0;
}
