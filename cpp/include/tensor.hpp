#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cassert>
#include <concepts>
#include <cmath>
#include <ostream>

template <typename T>
concept Numeric = std::integral<T> || std::floating_point<T>;

template <Numeric T>
class Tensor {
private:
    std::vector<T> data;
    std::vector<int> shape;
    std::vector<int> strides;

    //ostream friend function for printing tensor
    friend std::ostream& operator<<(std::ostream& os, const Tensor& t) {
        os << "Tensor(shape=[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            os << t.shape[i];
            if (i != t.shape.size() - 1) os << ", ";
        }
        os << "], data=[";
        for (size_t i = 0; i < t.data.size(); ++i) {
            os << t.data[i];
            if (i != t.data.size() - 1) os << ", ";
        }
        os << "])";
        return os;
    }

public: 
    //Constructor
    Tensor(const std::vector<int>& shape) : shape(shape) {
        int size = 1;
        strides.resize(shape.size());
        for (int i = shape.size() - 1; i >= 0; --i) {
            strides[i] = size;
            size *= shape[i];
        }
        data.resize(size);
        
    
    }
    static Tensor tensor_zeros(const std::vector<int>& shape) {
        Tensor t(shape);
        for (auto& val : t.data) {
            val = T(0);
        }
        return t;
    }
    

    //Fill with random values in [0, 1), floating-point types only
    static Tensor tensor_rand(const std::vector<int>& shape) {
        static_assert(std::floating_point<T>, "tensor_rand needs a floating-point type");
        Tensor t(shape);
        for (auto& val : t.data) {
            //divide in double by RAND_MAX + 1 so the result is below 1
            val = static_cast<T>(rand() / (RAND_MAX + 1.0));
            //converting to float can round a value just below 1 up to 1.0, so clamp it
            if (val >= T(1)) val = std::nextafter(T(1), T(0));
        }
        return t;
    }

    //setter and getters
    T& tensor_get(const std::vector<int>& indices) {
        assert(indices.size() == shape.size());
        int offset = 0;
        for(size_t i = 0; i < indices.size(); ++i) {
            offset += indices[i] * strides[i];
        }
        return data[offset];
    }

    void tensor_set(const std::vector<int>& indices, const T& value) {
        assert(indices.size() == shape.size());
        int offset = 0; 
        for(size_t i = 0; i < indices.size(); ++i) {
            offset += indices[i] * strides[i];
        }
        data[offset] = value;
    }

    const std::vector<int>& tensor_get_shape() const {
        return shape;
    }
    
    const std::vector<int>& tensor_get_strides() const {
        return strides; 
    }

    int tensor_get_size() const {
        return data.size();
    }

    int tensor_get_dim() const {
        return shape.size();
    }

    const std::vector<T>& tensor_data() const {
        return data;
    }

};

#endif // TENSOR_HPP
