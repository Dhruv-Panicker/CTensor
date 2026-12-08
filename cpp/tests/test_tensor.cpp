#include "tensor.hpp"
#include <assert.h>
#include <ostream>
#include <iostream>

//create / set / get / zeros / rand / free.

int main(void) {
    srand(time(NULL));   // seed once, so tensor_rand differs each run

    /* ---- 1. tensor_create [3,4]: shape and strides ---- */
    std::vector<int> shape = {3, 4};
    Tensor<float> t(shape);
    assert(&t != NULL);

    printf("=== tensor_create [3,4] ===\n");
    std::cout << t << std::endl;

    assert(t.tensor_get_dim() == 2);
    assert(t.tensor_get_size() == 12);
    assert(t.tensor_get_shape()[0] == 3 && t.tensor_get_shape()[1] == 4);     // shape [3,4]
    assert(t.tensor_get_strides()[0] == 4 && t.tensor_get_strides()[1] == 1); // strides [4,1]
    printf("[PASS] shape [3,4], strides [4,1], size 12\n\n");

    /* ---- 2. set [1,2] = 99.0f, get it back ---- */
    t.tensor_set({1, 2}, 99.0f);
    float got = t.tensor_get({1, 2});
    assert(got == 99.0f);
    printf("[PASS] set/get [1,2] == %.1f\n\n", got);

    // no need to free, stack allocated

    /* ---- 3. tensor_zeros: every element is 0.0f ---- */
    Tensor<float> z = Tensor<float>::tensor_zeros(shape);
    for (float v : z.tensor_data()) {
        assert(v == 0.0f);
    }
    printf("[PASS] tensor_zeros: all %d elements == 0.0f\n\n", z.tensor_get_size());

    /* ---- 4. tensor_rand: all elements in [0, 1) ---- */
    Tensor<float> r = Tensor<float>::tensor_rand(shape);
    printf("=== tensor_rand [3,4] ===\n");
    std::cout << r << std::endl;
    for (float v : r.tensor_data()) {
        assert(v >= 0.0f && v < 1.0f);
    }
    printf("[PASS] tensor_rand: all elements in [0, 1)\n\n");

    printf("ALL MEMORY AND INTIALIZATION CHECKS PASSED\n");
    return 0;
}
