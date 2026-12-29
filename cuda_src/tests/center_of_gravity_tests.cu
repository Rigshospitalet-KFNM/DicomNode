#include<array>
#include<cuda/std/array>

#include<gtest/gtest.h>

#include"test_helper.cuh"

#include "../gpu_code/center_of_gravity.cuh"

namespace CENTER_OF_GRAVITY_TESTS {
  constexpr static Extent<3> extent_234{2,3,4};
  TEST(CENTER_OF_GRAVITY_TEST, INDEX_FUNCTION_2x3x4) {
    EXPECT_EQ(extent_234.x(), 4);
    EXPECT_EQ(extent_234.y(), 3);
    EXPECT_EQ(extent_234.z(), 2);

    constexpr static std::array<u32, extent_234.elements()> expected_x {
      0,0,0,0,
      0,0,0,0,
      0,0,0,0,

      1,1,1,1,
      1,1,1,1,
      1,1,1,1
    };

    constexpr static std::array<u32, extent_234.elements()> expected_y {
      0,0,0,0,
      1,1,1,1,
      2,2,2,2,

      0,0,0,0,
      1,1,1,1,
      2,2,2,2
    };

    constexpr static std::array<u32, extent_234.elements()> expected_z {
      0,1,2,3,
      0,1,2,3,
      0,1,2,3,

      0,1,2,3,
      0,1,2,3,
      0,1,2,3
    };

    auto actual_x = initialize_array<extent_234.elements()>([&](u64 i) constexpr noexcept -> u32 {
      return CENTER_OF_GRAVITY::COG_REDUCE_FUNCTION<f32, DIMENSION::X>::index(i, extent_234);
    });

    auto actual_y = initialize_array<extent_234.elements()>([&](u64 i) constexpr noexcept -> u32 {
      return CENTER_OF_GRAVITY::COG_REDUCE_FUNCTION<f32, DIMENSION::Y>::index(i, extent_234);
    });

    auto actual_z = initialize_array<extent_234.elements()>([&](u64 i) constexpr noexcept -> u32  {
      return CENTER_OF_GRAVITY::COG_REDUCE_FUNCTION<f32, DIMENSION::Z>::index(i, extent_234);
    });

    for (u64 i = 0; i < extent_234.elements(); ++i) {
      EXPECT_EQ(expected_x[i], actual_x[i]);
      EXPECT_EQ(expected_y[i], actual_y[i]);
      EXPECT_EQ(expected_z[i], actual_z[i]);
    }
  }

  constexpr static Extent<3> extent_432{4,3,2};
  TEST(CENTER_OF_GRAVITY_TEST, INDEX_FUNCTION_4x3x2) {

    EXPECT_EQ(extent_432.x(), 2);
    EXPECT_EQ(extent_432.y(), 3);
    EXPECT_EQ(extent_432.z(), 4);

    const std::array<u32, extent_432.elements()> expected_x {
      0,0,
      0,0,
      0,0,

      1,1,
      1,1,
      1,1,

      2,2,
      2,2,
      2,2,

      3,3,
      3,3,
      3,3
    };

    const std::array<u32, extent_432.elements()> expected_y {
      0,0,
      1,1,
      2,2,

      0,0,
      1,1,
      2,2,

      0,0,
      1,1,
      2,2,

      0,0,
      1,1,
      2,2
    };

    std::array<u32, extent_432.elements()> expected_z {
      0,1,
      0,1,
      0,1,

      0,1,
      0,1,
      0,1,

      0,1,
      0,1,
      0,1,

      0,1,
      0,1,
      0,1
    };

    auto actual_x = initialize_array<extent_432.elements()>([&](u64 i) constexpr noexcept -> u32 {
      return CENTER_OF_GRAVITY::COG_REDUCE_FUNCTION<f32, DIMENSION::X>::index(i, extent_432);
    });

    auto actual_y = initialize_array<extent_432.elements()>([&](u64 i) constexpr noexcept -> u32 {
      return CENTER_OF_GRAVITY::COG_REDUCE_FUNCTION<f32, DIMENSION::Y>::index(i, extent_432);
    });

    auto actual_z = initialize_array<extent_432.elements()>([&](u64 i) constexpr noexcept -> u32  {
      return CENTER_OF_GRAVITY::COG_REDUCE_FUNCTION<f32, DIMENSION::Z>::index(i, extent_432);
    });

    for (u64 i = 0; i < extent_432.elements(); ++i) {
      EXPECT_EQ(expected_x[i], actual_x[i]);
      EXPECT_EQ(expected_y[i], actual_y[i]);
      EXPECT_EQ(expected_z[i], actual_z[i]);
    }
  }
}