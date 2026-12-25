clang++ -O3 -std=c++23 -Wall \
    -Xpreprocessor -fopenmp \
    -I"$(brew --prefix libomp)/include" \
    -I"$(brew --prefix eigen)/include/eigen3" \
    -DEIGEN_USE_BLAS -Iinclude main.cpp \
    -L"$(brew --prefix libomp)/lib" -lomp \
    -framework Accelerate -o ./build/out && ./build/out
