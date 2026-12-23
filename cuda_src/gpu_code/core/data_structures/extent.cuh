#pragma once

#include<array>

#include<cuda/std/optional>
#include <cuda/std/utility>

#include"flat_index.cuh"
#include"../declarations.cuh"
#include"../grid.cuh"

//namespace dicomnode {


/**
 * @brief Struct containing the size information or extent of a volume, image or
 * texture.
 *  Data is stored in Z,Y,X
 */
template<u8 DIMENSIONS>
struct Extent final {
  static_assert(DIMENSIONS > 0);
  u32 sizes[DIMENSIONS]{}; // this zero initializes the array

  // Default constructor is need because otherwise the next constructor is used
  // which fails as no arguments fails static assert
  constexpr Extent() = default;

  template<typename... Args>
  constexpr __device__ __host__ explicit Extent(Args... args) noexcept : sizes{static_cast<u32>(args)...}{
    static_assert(sizeof...(args) == DIMENSIONS, "Got an incorrect number of args");
  };

  constexpr __device__ __host__ uint32_t& operator[](const uint8_t i) {
    return sizes[i];
  }

  constexpr __device__ __host__ const uint32_t& operator[](const uint8_t i) const {
    return sizes[i];
  }

  constexpr __device__ __host__ bool operator==(const Extent<DIMENSIONS>& other) const {
    #pragma unroll
    for (u8 i = 0; i < DIMENSIONS; i++) {
      if (this->sizes[i] != other.sizes[i]) {
        return false;
      }
    }

    return true;
  }

  constexpr __device__ __host__ Index<DIMENSIONS> central_point() const noexcept {
    Index<DIMENSIONS> index;

    for (u8 i = 0; i < DIMENSIONS; i++) {
      index[i] = (this->sizes[i] - 1) / 2;
    }

    return index;
  }

  /**
   * @brief Checks in the index inside of the extent
   *
   * @param index
   * @return __device__
   */
  constexpr __device__ __host__ bool contains(const Index<DIMENSIONS> index) const {
    bool in = true;
    #pragma unroll
    for(u8 i = 0; i < DIMENSIONS; i++){
      in &= 0 <= index[i] && cuda::std::cmp_less(index[i], sizes[DIMENSIONS - (i + 1)]);
    }

    return in;
  }

  template<typename... Args>
  constexpr __device__ __host__ bool contains(const Args... args) const {
    static_assert(sizeof...(args) == DIMENSIONS);
    return contains(Index({static_cast<int32_t>(args)...}));
  }

  constexpr __device__ __host__ FlatIndex flat_index(const Index<DIMENSIONS>& index) const {
    if(!contains(index)){
      return {};
    }

    u32 return_val = 0;
    u32 dimension_temp = 1;

    #pragma unroll
    for(u8 i = 0; i < DIMENSIONS; i++){
      return_val += index[i] * dimension_temp;
      dimension_temp *= sizes[DIMENSIONS - (i + 1)];
    }

    return FlatIndex{.index=return_val};
  }

  template<typename... Args>
  constexpr __device__ __host__ FlatIndex flat_index(const Args... args) const {
    static_assert(sizeof...(args) == DIMENSIONS);
    Index index = Index<DIMENSIONS>(args...);

    return flat_index(index);
  }

  constexpr __device__ __host__ Index<DIMENSIONS> from_flat_index(u64 flat_index) const {
    int32_t coordinates[DIMENSIONS];
    uint64_t dimension_temp = 1;

    #pragma unroll
    for(u8 dim = 0; dim < DIMENSIONS; dim++){
      const u32& extent = sizes[DIMENSIONS - (dim + 1)];
      coordinates[dim] = (flat_index % (dimension_temp * extent))
        / dimension_temp;
      dimension_temp *= extent;
    }

    return Index<DIMENSIONS>(coordinates);
  }

  constexpr __device__ __host__ Index<DIMENSIONS> from_flat_index(FlatIndex flat_index) const {
    int32_t coordinates[DIMENSIONS];
    uint64_t dimension_temp = 1;

    #pragma unroll
    for(u8 dim = 0; dim < DIMENSIONS; dim++){
      const u32& extent = sizes[DIMENSIONS - (dim + 1)];
      coordinates[dim] = (flat_index % (dimension_temp * extent))
        / dimension_temp;
      dimension_temp *= extent;
    }

    return Index<DIMENSIONS>(coordinates);
  }

  [[nodiscard]] constexpr __device__ __host__ const u32& x() const noexcept {
    return sizes[DIMENSIONS - 1];
  }

  [[nodiscard]] constexpr __device__ __host__ const u32& y() const noexcept {
    static_assert(DIMENSIONS > 1);
    return sizes[DIMENSIONS - 2];
  }

  [[nodiscard]] constexpr __device__ __host__ const u32& z() const noexcept {
    static_assert(DIMENSIONS > 2);
    return sizes[DIMENSIONS - 3];
  }

  constexpr __device__ __host__ u32* begin() noexcept {
    return sizes;
  }

  constexpr __device__ __host__ u32* end() noexcept {
    return sizes + DIMENSIONS;
  }

  [[nodiscard]] constexpr __device__ __host__ const u32* begin() const noexcept{
    return sizes;
  }

  [[nodiscard]] constexpr __device__ __host__ const u32* end() const noexcept{
    return sizes + DIMENSIONS;
  }

  /**
   * @brief Returns the number of elements that is covered by this extent
   *
   * @return __device__ the number of elements
   */
  [[nodiscard]] constexpr __device__  __host__ size_t elements() const noexcept {
    size_t size = 1;

    #pragma unroll
    for(u8 i = 0; i < DIMENSIONS; i++){
      size *= sizes[i];
    }

    return size;
  }

  [[nodiscard]] constexpr static u8 dimensionality() {
    return DIMENSIONS;
  }

  __host__ dicomNodeError_t set_dimensions(const std::vector<ssize_t>& dims){
    if(dims.size() != DIMENSIONS){
      return INPUT_SIZE_MISMATCH;
    }

    for(int i = 0; const ssize_t& dim : dims){
      if(dim <= 0){
        return dicomNodeError_t::NON_POSITIVE_SHAPE;
      }
      sizes[i] = dim;
      i++;
    }

    return dicomNodeError_t::SUCCESS;
  }

  template<u8 ARRAY_SIZE>
  [[nodiscard]] __host__ dicomNodeError_t set_dimensions(const std::array<ssize_t, ARRAY_SIZE>& dims){
    static_assert(ARRAY_SIZE == DIMENSIONS);

    for(u8 i = 0; const ssize_t& dim : dims){
      if(dim <= 0){
        return dicomNodeError_t::NON_POSITIVE_SHAPE;
      }
      sizes[i] = dim;
      i++;
    }
    return dicomNodeError_t::SUCCESS;
  }

};

Extent() -> Extent<3>;

//static_assert(CExtent<Extent, 3>); // I think there's some template magic wrong here

//}

template<dim3 THREAD_BLOCK>
constexpr dim3 get_envelope_grid(const Extent<3> extent) noexcept {
  return dim3{
    envelope_length<THREAD_BLOCK.x>(extent.x()),
    envelope_length<THREAD_BLOCK.y>(extent.y()),
    envelope_length<THREAD_BLOCK.z>(extent.z()),
  };
}

template<u8 DIMENSIONS>
struct IndexIterator {
  Extent<DIMENSIONS> extent;

  struct iterator {
    Extent<DIMENSIONS> extent;
    u64 flat_index = 0;

    constexpr Index<DIMENSIONS> operator*() const noexcept {
      return Index<DIMENSIONS>(flat_index, extent);
    };

    constexpr iterator& operator++() noexcept {
      flat_index++;
      return *this;
    }

    constexpr iterator operator++(int) noexcept {
      iterator old = *this;
      ++*this;
      return old;
    }

    constexpr bool operator==(const iterator& other) const noexcept {
      return flat_index == other.flat_index;
    }
  };
  constexpr iterator begin() const noexcept {
    return iterator{.extent = extent};
  }

  constexpr iterator end() const noexcept {
    return iterator{ .extent = extent, .flat_index=extent.elements()};
  }
};
