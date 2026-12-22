clang++ -O3 -std=c++23 -Wall \
    -I"$(brew --prefix eigen)/include/eigen3" \
    -DEIGEN_USE_BLAS -Iinclude main.cpp \
    -framework Accelerate -o ./build/out && ./build/out
