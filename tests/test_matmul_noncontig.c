#include "tensor.h"

// Verifies matmul rejects non-contiguous inputs.
// a is [2,3]; its transpose is a [3,2] view with strides [1,3] (not contiguous).
// b is [2,2], so the inner dims match (2 == 2) and only the contiguity check
// can fire. tensor_matmul should print an error and exit(1).
// The Makefile runs this and checks for a non-zero exit code.

int main(void) {
    int as[2] = {2, 3};
    int bs[2] = {2, 2};

    Tensor *a   = tensor_rand(as, 2);
    Tensor *b   = tensor_rand(bs, 2);
    Tensor *a_t = tensor_transpose(a);   // view, shares a's data

    Tensor *c = tensor_matmul(a_t, b);   // expected: print error + exit(1)

    // Unreachable if the contiguity check fires.
    printf("ERROR: tensor_matmul did not exit on non-contiguous input\n");
    tensor_free(c);
    tensor_free(a_t);   // free the view before the tensor that owns the data
    tensor_free(a);
    tensor_free(b);
    return 0;
}
