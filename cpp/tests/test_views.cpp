#include "tensor.hpp"
#include <cassert>
#include <cstdio>

// Views: reshape, transpose, contiguous, and shared ownership of the data buffer.
// Port of tests/test_views.c. The owns_data checks are replaced by checks on whether
// two tensors share the same buffer, plus a test that a view outlives its original.

// Fill a [rows, cols] tensor with 0, 1, 2, ... in row-major order.
static void fill_iota(Tensor<float>& t, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            t.tensor_get({i, j}) = (float)(i * cols + j);
}

// True if two tensors use the same data buffer.
static bool same_buffer(const Tensor<float>& a, const Tensor<float>& b) {
    return &a.tensor_data() == &b.tensor_data();
}

int main(void) {

    /* ---- a freshly created tensor is contiguous ---- */
    {
        Tensor<float> t({3, 4});
        assert(t.is_contiguous());
        printf("[PASS] new tensor is contiguous\n");
    }

    /* ---- tensor_reshape [3,4] -> [2,6]: shares data, correct access ---- */
    {
        Tensor<float> t({3, 4});
        fill_iota(t, 3, 4);   // 0..11

        Tensor<float> r = Tensor<float>::tensor_reshape(t, {2, 6});

        assert(same_buffer(r, t));   // same buffer, no copy
        assert(r.tensor_get_size() == t.tensor_get_size());
        assert(r.tensor_get_shape()[0] == 2 && r.tensor_get_shape()[1] == 6);
        assert(r.tensor_get_strides()[0] == 6 && r.tensor_get_strides()[1] == 1);

        // r[1][2] -> flat 1*6+2 = 8 -> value 8
        assert(r.tensor_get({1, 2}) == 8.0f);

        // writing through the view changes the original
        r.tensor_get({0, 0}) = 42.0f;
        assert(t.tensor_get({0, 0}) == 42.0f);
        printf("[PASS] tensor_reshape: shared data, correct shape/strides/access\n");
    }

    /* ---- tensor_transpose [3,4] -> [4,3]: get(tr,{i,j}) == get(t,{j,i}) ---- */
    {
        Tensor<float> t({3, 4});
        fill_iota(t, 3, 4);

        Tensor<float> tr = Tensor<float>::tensor_transpose(t);

        assert(same_buffer(tr, t));   // view shares data
        assert(tr.tensor_get_dim() == 2);
        assert(tr.tensor_get_size() == t.tensor_get_size());
        assert(tr.tensor_get_shape()[0] == 4 && tr.tensor_get_shape()[1] == 3);
        assert(!tr.is_contiguous());

        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 3; j++)
                assert(tr.tensor_get({i, j}) == t.tensor_get({j, i}));
        printf("[PASS] tensor_transpose: get(tr,{i,j}) == get(t,{j,i})\n");
    }

    /* ---- tensor_contiguous on a transposed view: fresh row-major copy ---- */
    {
        Tensor<float> t({3, 4});
        fill_iota(t, 3, 4);

        Tensor<float> tr = Tensor<float>::tensor_transpose(t);   // [4,3], non-contiguous
        Tensor<float> c  = Tensor<float>::tensor_contiguous(tr); // fresh [4,3], row-major

        assert(!same_buffer(c, t));   // new buffer, not shared
        assert(c.is_contiguous());
        assert(c.tensor_get_shape()[0] == 4 && c.tensor_get_shape()[1] == 3);
        assert(c.tensor_get_strides()[0] == 3 && c.tensor_get_strides()[1] == 1);

        // same logical values as the view it copied
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 3; j++)
                assert(c.tensor_get({i, j}) == tr.tensor_get({i, j}));

        // memory is now in row-major order of the transposed view: 0 4 8 1 5 9 ...
        const std::vector<float>& d = c.tensor_data();
        assert(d[0] == 0.0f && d[1] == 4.0f && d[2] == 8.0f && d[3] == 1.0f);
        printf("[PASS] tensor_contiguous: fresh row-major copy, values match\n");
    }

    /* ---- a view keeps the buffer alive after the original is destroyed ---- */
    {
        // t only exists inside the lambda, so it is destroyed before the view is used
        auto make_view = []() {
            Tensor<float> t({3, 4});
            fill_iota(t, 3, 4);
            return Tensor<float>::tensor_transpose(t);
        };
        Tensor<float> tr = make_view();

        // under make memcheck, AddressSanitizer reports a use-after-free here
        // if the buffer was freed along with t
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 3; j++)
                assert(tr.tensor_get({i, j}) == (float)(j * 4 + i));
        printf("[PASS] view outlives its original, data still valid\n");
    }

    printf("ALL VIEW CHECKS PASSED\n");
    return 0;
}
