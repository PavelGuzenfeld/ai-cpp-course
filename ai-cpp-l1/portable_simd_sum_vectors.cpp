#include <algorithm> // for std::transform
#include <execution> // for std::execution::unseq
#include <pybind11/numpy.h> // py::array_t, a view of a NumPy buffer
#include <pybind11/pybind11.h> // Pybind11 library

namespace py = pybind11;

using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

auto portable_simd_sum_vectors (const IntArray &a, const IntArray &b) -> IntArray
{
    // Assure that the arrays are the same size
    if (a.size() != b.size())
    {
        // throw an exception
        throw std::runtime_error("Vectors must be the same size");
    }
    
    
    // Create an array to store the result with the same size as the input arrays
    IntArray result(a.size());


    /*
        param1: Pointer to the first element of the first array
        param2: Pointer past the last element of the first array
        param3: Pointer to the first element of the second array
        param4: Pointer to the first element of the result array
        param5: Lambda function that takes two integers and returns their sum
        std::execution::unseq allows the compiler to use SIMD instructions
    */
    std::transform(std::execution::unseq, a.data(), a.data() + a.size(), b.data(), result.mutable_data(),
    [](int x, int y)
                   { return x + y; });

    return result;
}

// module name: portable_simd_sum_vectors, as m
PYBIND11_MODULE(portable_simd_sum_vectors, m) 
{
    // module docstring
    m.doc() = "Portable SIMD sum of two vectors";
    // function docstring
    // function name, function pointer, function docstring
    m.def("portable_simd_sum_vectors", &portable_simd_sum_vectors, "Portable SIMD sum of two vectors");
}


// More details:
/*
    std::vector - a dynamic(on the heap) array that can change its size
    std::vector::size - returns the number of elements in a vector
    https://en.cppreference.com/w/cpp/container/vector

    std::transform - applies a function to each element of two ranges and stores the result in a third range
    https://en.cppreference.com/w/cpp/algorithm/transform

    std::execution::unseq - allows the compiler to use SIMD instructions
    Requires C++17 or later
    Linking with -ltbb is required
    https://en.cppreference.com/w/cpp/algorithm/execution_policy_tag


    std::runtime_error - an exception that can be thrown when a runtime error occurs
    https://en.cppreference.com/w/cpp/error/runtime_error

    std::begin - returns an iterator to the beginning of a container
    std::end - returns an iterator to the end of a container
    https://en.cppreference.com/w/cpp/iterator/begin
    https://en.cppreference.com/w/cpp/iterator/end

*/
