import timeit
import numpy as np
import portable_simd_sum_vectors

# define pure python sum
def python_sum(a, b):
    return [x + y for x, y in zip(a, b)]

# define numpy sum
def numpy_sum(a, b):
    return np.add(a, b)


def measure(size=10**6, number=10):
    a_list = list(range(size))
    b_list = list(range(size))
    a_array = np.arange(size, dtype=np.int32)
    b_array = np.arange(size, dtype=np.int32)

    return {
        "python": timeit.timeit(lambda: python_sum(a_list, b_list), number=number),
        "numpy": timeit.timeit(lambda: numpy_sum(a_array, b_array), number=number),
        "cpp_simd": timeit.timeit(
            lambda: portable_simd_sum_vectors.portable_simd_sum_vectors(a_array, b_array),
            number=number,
        ),
    }


if __name__ == "__main__":
    times = measure()
    print(f"Python Sum: {times['python']:.4f} seconds")
    print(f"NumPy Sum: {times['numpy']:.4f} seconds")
    print(f"C++ SIMD Sum: {times['cpp_simd']:.4f} seconds")
