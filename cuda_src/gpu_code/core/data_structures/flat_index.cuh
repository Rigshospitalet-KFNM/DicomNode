#pragma once

#include <limits>
#include "../declarations.cuh"

struct FlatIndex final {
  u32 index = UINT32_MAX;

  [[nodiscard]] constexpr __device__ __host__ bool has_value() const noexcept {
    return index != UINT32_MAX;
  }

  constexpr __device__ __host__ operator u32&() noexcept {
    return index;
  }

  constexpr __device__ __host__ operator const u32&() const noexcept {
    return index;
  }

  [[nodiscard]] constexpr __device__ __host__ const u32& value() const noexcept {
    return index;
  }
};