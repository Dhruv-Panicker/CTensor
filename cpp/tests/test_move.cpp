#include "tensor.hpp"
#include <cassert>
#include <cstdio>
#include <type_traits>
#include <utility>

// Copy and move semantics. A copy shares the data buffer with the original.
// A move hands the buffer over without copying it or changing the owner count.

// Fails to compile if Tensor's move constructor can throw.
static_assert(std::is_nothrow_move_constructible_v<Tensor<float>>,
              "Tensor move constructor must be noexcept");

// Fill a [rows, cols] tensor with 0, 1, 2, ... in row-major order.
static void fill_iota(Tensor<float>& t, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            t.tensor_get({i, j}) = (float)(i * cols + j);
}

int main(void) {

    /* ---- copy: both tensors share the buffer, use count goes to 2 ---- */
    {
        Tensor<float> a({3, 4});
        fill_iota(a, 3, 4);
        assert(a.tensor_data_use_count() == 1);

        Tensor<float> b = a;   // copy

        assert(a.tensor_data_use_count() == 2);
        assert(b.tensor_data_use_count() == 2);
        assert(&a.tensor_data() == &b.tensor_data());   // same buffer
        printf("[PASS] copy shares the buffer, use count 2\n");
    }

    /* ---- move: b takes a's buffer, use count stays 1 ---- */
    {
        Tensor<float> a({3, 4});
        fill_iota(a, 3, 4);
        const std::vector<float>* before = &a.tensor_data();

        Tensor<float> b = std::move(a);   // move, a must not be used after this

        assert(b.tensor_data_use_count() == 1);
        assert(&b.tensor_data() == before);   // same buffer, nothing copied
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
                assert(b.tensor_get({i, j}) == (float)(i * 4 + j));
        printf("[PASS] move transfers the buffer, use count 1, values unchanged\n");
    }

    printf("ALL MOVE CHECKS PASSED\n");
    return 0;
}
