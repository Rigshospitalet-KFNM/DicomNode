#pragma once

#include "../declarations.cuh"

struct Affine {
    SquareMatrix<4> matrix{
        1,0,0,0,
        0,1,0,0,
        0,0,1,0,
        0,0,0,1
    };
};

