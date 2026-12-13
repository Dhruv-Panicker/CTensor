#include "tensor.hpp"
#include <cstdio>

// Port of tests/test_reshape_mismatch.c.
// Verifies reshape rejects a shape whose element count differs.
// t is [3,4] (12 elements); reshaping to [2,5] (10) is invalid, so the
// element-count assert in tensor_reshape should abort the program.
// The Makefile runs fail_*.cpp tests and checks for a non-zero exit code.

int main(void) {
    Tensor<float> t({3, 4});   // 12 elements

    Tensor<float>::tensor_reshape(t, {2, 5});   // 10 elements: expected to abort

    // Unreachable if the count check fires.
    printf("ERROR: tensor_reshape did not exit on element-count mismatch\n");
    return 0;
}
