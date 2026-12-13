#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cassert>
#include <concepts>
#include <cmath>
#include <ostream>
#include <memory>
#include <algorithm>

template <typename T>
concept Numeric = std::integral<T> || std::floating_point<T>;

template <Numeric T>
class Tensor {
private:
    std::shared_ptr<std::vector<T>> data;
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
        for (size_t i = 0; i < t.data->size(); i++) {
            os << (*t.data)[i];
            if (i != t.data->size() - 1) os << ", ";
        }
        os << "])";
        return os;
    }

    //create a view constructor using make_shared data pointer
    Tensor(std::shared_ptr<std::vector<T>> data, std::vector<int> shape, std::vector<int> strides) {
        this->data = std::move(data);
        this->shape = std::move(shape);
        this->strides = std::move(strides);
    }

public: 
    Tensor() = default;                               // Default constructor

    // Rule of Five
    ~Tensor() = default;                              // 1. Destructor
    Tensor(const Tensor&) = default;                 // 2. Copy constructor
    Tensor& operator=(const Tensor&) = default;      // 3. Copy assignment operator
    Tensor(Tensor&&) noexcept = default;             // 4. Move constructor
    Tensor& operator=(Tensor&&) noexcept = default;
    //Constructor
    Tensor(const std::vector<int>& shape) : shape(shape) {
        int size = 1;
        strides.resize(shape.size());
        for (int i = shape.size() - 1; i >= 0; --i) {
            strides[i] = size;
            size *= shape[i];
        }
        data = std::make_shared<std::vector<T>>(size);
        
    
    }
    static Tensor tensor_zeros(const std::vector<int>& shape) {
        Tensor t(shape);
        for (auto& val : *(t.data)) {
            val = T(0);
        }
        return t;
    }
    

    //Fill with random values in [0, 1), floating-point types only
    static Tensor tensor_rand(const std::vector<int>& shape) {
        static_assert(std::floating_point<T>, "tensor_rand needs a floating-point type");
        Tensor t(shape);
        for (auto& val : *(t.data)) {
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
        return (*data)[offset];
    }

    void tensor_set(const std::vector<int>& indices, const T& value) {
        assert(indices.size() == shape.size());
        int offset = 0; 
        for(size_t i = 0; i < indices.size(); ++i) {
            offset += indices[i] * strides[i];
        }
        (*data)[offset] = value;
    }

    const std::vector<int>& tensor_get_shape() const {
        return shape;
    }
    
    const std::vector<int>& tensor_get_strides() const {
        return strides; 
    }

    int tensor_get_size() const {
        return data->size();
    }

    int tensor_get_dim() const {
        return shape.size();
    }

    const std::vector<T>& tensor_data() const {
        return *data;
    }

    int tensor_data_use_count() const {
        return data.use_count();
    }

    //operations 

    static Tensor tensor_reshape(const Tensor& t, const std::vector<int>& new_shape) {
        assert(t.is_contiguous());
        //use the private constructor to create a view with the same data but new shape and strides
        int size = 1;
        std::vector<int> new_strides(new_shape.size());
        for (int i = new_shape.size() - 1; i >= 0; --i) {
            new_strides[i] = size;
            size *= new_shape[i];
        }
        assert(size == t.tensor_get_size());
        return Tensor(t.data, new_shape, std::move(new_strides));
    }

    static Tensor tensor_transpose(const Tensor& t) {
        std::vector<int> new_shape = t.tensor_get_shape();
        std::reverse(new_shape.begin(), new_shape.end());
        std::vector<int> new_strides = t.tensor_get_strides();
        std::reverse(new_strides.begin(), new_strides.end());
        return Tensor(t.data, std::move(new_shape), std::move(new_strides));
    }
    
    //Return a copy of t with its own buffer, laid out in row-major order
    static Tensor tensor_contiguous(const Tensor& t) {
        //public constructor: same shape, brand-new buffer, normal row-major strides
        Tensor out(t.shape);

        //walk every slot of the new buffer in order
        for (int flat = 0; flat < out.tensor_get_size(); ++flat) {
            //turn the slot number into a logical index and find where that index
            //lives in t's buffer, using t's strides
            int remaining = flat;
            int src = 0;
            for (size_t d = 0; d < t.shape.size(); ++d) {
                int idx = remaining / out.strides[d];   //logical index in dimension d
                remaining %= out.strides[d];
                src += idx * t.strides[d];
            }
            (*out.data)[flat] = (*t.data)[src];
        }
        return out;
    }

    bool is_contiguous() const {
        int size = 1;
        for (int i = shape.size() - 1; i >= 0; --i) {
            if (strides[i] != size) return false;
            size *= shape[i];
        }
        return true;
    }

};

#endif // TENSOR_HPP
