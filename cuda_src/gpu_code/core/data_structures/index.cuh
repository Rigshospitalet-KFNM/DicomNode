#pragma once

#include<cuda/std/utility> // make index_sequence

#include"../declarations.cuh"

#include"flat_index.cuh"
/**
 * @brief An index in X,Y,Z,... coordinates
 *
 * @tparam DIMENSIONS - Number of Dimension of the index
 */
template<u8 DIMENSIONS>
struct Index final {
  static_assert(DIMENSIONS > 0);
  // Negative number would indicate and out of image index
  i32 coordinates[DIMENSIONS]{};

  constexpr Index() noexcept = default;

  template<typename T, size_t... idx_seq>
  constexpr __device__ __host__ Index(const T& arr, cuda::std::index_sequence<idx_seq...>)
    noexcept : coordinates{static_cast<i32>(arr[idx_seq])...} { }

  template<typename T>
  constexpr __device__ __host__ Index(const T (&arr)[DIMENSIONS]) noexcept :
    Index(arr, cuda::std::make_index_sequence<DIMENSIONS>()) {}

  template<typename... Args>
  constexpr __device__ __host__ Index(const Args... args) noexcept
    : coordinates{static_cast<i32>(args)...} {
    static_assert(sizeof...(args) == DIMENSIONS);
  };

  constexpr __device__ __host__ Index(const u64& flat_index, const Extent<DIMENSIONS>& extent) noexcept {
    u64 dimension_temp = 1;

    #pragma unroll
    for(u8 dim = 0; dim < DIMENSIONS; dim++){
      const u32& extent_dim = extent[DIMENSIONS - (dim + 1)]; // Extent store z,y,x while indexes are x,y,z
      coordinates[dim] = (flat_index % (dimension_temp * extent_dim))
        / dimension_temp;
      dimension_temp *= extent_dim;
    }
  }

  constexpr __device__ __host__ Index(const FlatIndex& flat_index, const Extent<DIMENSIONS>& extent) noexcept{
    u64 dimension_temp = 1;

    #pragma unroll
    for(u8 dim = 0; dim < DIMENSIONS; dim++){
      const u32& extent_dim = extent[DIMENSIONS - (dim + 1)]; // Extent store z,y,x while indexes are x,y,z

      coordinates[dim] = (flat_index % (dimension_temp * extent_dim))
        / dimension_temp;
      dimension_temp *= extent_dim;
    }
  }

  constexpr __device__ __host__  i32& operator[](const u8 idx) noexcept {
    // you can't put a static assert in here :(
    return coordinates[idx];
  }

  constexpr __device__ __host__ i32 operator[](const u8 idx) const noexcept {
    return coordinates[idx];
  }

  constexpr __device__ __host__ Index<DIMENSIONS> operator+(const Index<DIMENSIONS>& other) const {
    Index<DIMENSIONS> return_index{coordinates};

    #pragma unroll
    for (u8 dim = 0; dim < DIMENSIONS; ++dim){
      return_index[dim] += other[dim];
    }

    return return_index;
  }

  [[nodiscard]] constexpr __device__ __host__ const i32& x() const {
    return coordinates[0];
  }

  [[nodiscard]] constexpr __device__ __host__ const i32& y() const {
    static_assert(DIMENSIONS > 1);
    return coordinates[1];
  }

  [[nodiscard]] constexpr __device__ __host__ const i32& z() const {
    static_assert(DIMENSIONS > 2);
    return coordinates[2];
  }

  constexpr __device__ __host__ bool operator==(const Index<DIMENSIONS>& other) const {
    #pragma unroll
    for(u8 i = 0; i < DIMENSIONS; i++){
      if(coordinates[i] != other[i]){
        return false;
      }
    }

    return true;
  }
};

/**
 * @brief Converts a number to an Index with the binary values of that number.
 * For instance 13 is 0x1101 would return an index with values 1,0,1,1. ~ Remember x,y,z ordering of Indexes.
 * This is useful for traversing corners of a N-dimensional cube.
 * @tparam DIMENSION The dimensionality of the cube
 * @param dimensional_count a Number between 0 and 1 << DIMENSIONS
 * @return
 */
template<u8 DIMENSION>
constexpr __device__ __host__ Index<DIMENSION> dimensional_offset(const u8 dimensional_count) noexcept {
  Index<DIMENSION> return_index;

  #pragma unroll
  for (u8 dim = 0; dim < DIMENSION; dim++){
    return_index[dim] = (dimensional_count >> dim) & 1 ? 1 : 0; // Optimizer will convert bool to
  }

  return return_index;
}

__device__ inline Index<3> get_gidx() {
  return Index<3>{
    blockDim.x * blockIdx.x + threadIdx.x,
    blockDim.y * blockIdx.y + threadIdx.y,
    blockDim.z * blockIdx.z + threadIdx.z
  };
}

__device__ inline Index<3> get_local_index() {
  return Index<3>{
    threadIdx.x,
    threadIdx.y,
    threadIdx.z
  };
}