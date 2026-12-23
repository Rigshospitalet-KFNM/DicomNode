#pragma once

#include"../declarations.cuh"

#include<cuda/std/utility>

/**
 * @brief A point in an N-dimensional Space
 *
 * @tparam DIMENSIONS - The number of dimensions in the point.
 */
template<uint8_t DIMENSIONS>
struct Point final {
  float points[DIMENSIONS]{};

  Point() noexcept = default;

  template<typename T, size_t... idx_seq>
  constexpr __device__ __host__ Point(
    const T& arr, cuda::std::index_sequence<idx_seq...>
  ) noexcept : points{static_cast<float>(arr[idx_seq])...} {}

  constexpr __device__ __host__ Point(Index<DIMENSIONS> idx) noexcept
    : Point(idx.coordinates, cuda::std::make_index_sequence<DIMENSIONS>{}) {}

  template<typename... Args>
  constexpr __device__ __host__ Point(Args... args) noexcept
    : points{static_cast<float>(args)...} {
    static_assert(sizeof...(args) == DIMENSIONS);
  }

  constexpr Point<DIMENSIONS>(const Point&) noexcept = default;
  constexpr Point<DIMENSIONS>& operator=(const Point& other) noexcept = default;

  constexpr __host__ __device__ volatile Point<DIMENSIONS>& operator=(const Point& other) volatile {
    for (u8 i = 0; i < DIMENSIONS; i++) {
      points[i] = other[i];
    }
    return *this;
  }

  template<typename T>
  constexpr __device__ __host__ f32& operator[](const T& i) noexcept {
    return points[i];
  }

  template<typename T>
  constexpr __device__ __host__ volatile f32& operator[](const T& i) volatile {
    return points[i];
  }

  template<typename T>
   __device__ __host__ const volatile f32& operator[](const T& i) volatile const noexcept  {
    return points[i];
  }

  template<typename T>
  constexpr __device__ __host__ const f32& operator[](const T& i) const noexcept {
    return points[i];
  }

  [[nodiscard]] constexpr __device__ __host__ bool operator==(const Point& other) const noexcept {
    #pragma unroll
    for (u8 i = 0; i < DIMENSIONS; i++) {
      if (this->points[i] != other[i]) {
        return false;
      }
    }

    return true;
  }


  [[nodiscard]] constexpr __device__ __host__ Point operator*(const SquareMatrix<DIMENSIONS>& m) const noexcept {
    Point v; // It's zero initialized!
    #pragma unroll
    for(u8 j = 0; j < DIMENSIONS; j++){
      #pragma unroll
      for(u8 i = 0; i < DIMENSIONS; i++){
        v[j] += points[i] * m[m.idx(j, i)];
      }
    }

    return v;
  }

  [[nodiscard]] constexpr __device__ __host__ Point operator-(const Point& other) const noexcept {
    Point v; // It's zero initialized!
    #pragma unroll
    for(u8 i = 0; i < DIMENSIONS; i++){
      v[i] = points[i] - other[i];
    }

    return v;
  }

  constexpr __device__ __host__ Point operator-=(const Point& other) noexcept {
    #pragma unroll
    for(u8 i = 0; i < DIMENSIONS; i++){
      points[i] -= other[i];
    }

    return *this;
  }

  [[nodiscard]] constexpr __device__ __host__ Point<DIMENSIONS> operator+(const Point<DIMENSIONS>& other) const noexcept {
    Point<DIMENSIONS> v; // It's zero initialized!
    #pragma unroll
    for(u8 i = 0; i < DIMENSIONS; i++){
      v[i] = points[i] + other[i];
    }

    return v;
  }

  constexpr __device__ __host__ Point<DIMENSIONS>& operator +=(const Point<DIMENSIONS>& other) noexcept {
    #pragma unroll
    for(u8 i = 0; i < DIMENSIONS; i++){
      points[i] += other[i];
    }

    return *this;
  }

  [[nodiscard]] static constexpr __host__ __device__ size_t elements() {
    return DIMENSIONS;
  }

  constexpr __device__ __host__ Point<DIMENSIONS> operator/(const f32& value) const noexcept {
    Point<DIMENSIONS> v;

  #pragma unroll
    for (u8 i = 0; i < DIMENSIONS; i++) {
      v[i] = points[i] / value;
    }

    return v;
  }

  constexpr __device__ __host__ Point<DIMENSIONS>& operator/=(const f32& value) noexcept {
  #pragma unroll
    for (u8 i = 0; i < DIMENSIONS; i++) {
      points[i] /= value;
    }

    return *this;
  }
};
