#pragma once

#include<cuda/cmath>
#include<cuda/std/array>
#include<cuda/std/limits>

#include "center_of_gravity.cuh"
#include"core/core.cuh"
#include"linear_interpolation.cuh"
#include"map_reduce.cuh"


namespace REGISTRATION {
  struct ImageTranslation final {
    // Scale is from the Center
    f32 scale = 1.0f;
    Point<3> translations = {0.0f,0.0f,0.0f};
    // Rotation are from the center of the Image in radians
    cuda::std::array<f32, 3> rotations = {0.0f,0.0f,0.0f};
  };

  [[nodiscard]] __host__ __device__ inline SquareMatrix<3> to_linear(const ImageTranslation& translation) {
    SquareMatrix<3> scale {
      translation.scale, 0.0f, 0.0f,
      0.0f, translation.scale, 0.0f,
      0.0f, 0.0f, translation.scale
    };

    const f32 cos_x = cos(translation.rotations[0]);
    const f32 cos_y = cos(translation.rotations[1]);
    const f32 cos_z = cos(translation.rotations[2]);
    const f32 sin_x = sin(translation.rotations[0]);
    const f32 sin_y = sin(translation.rotations[1]);
    const f32 sin_z = sin(translation.rotations[2]);

    const SquareMatrix<3> rotation_x = {
      1.0f,0.0f,0.0f,
      0.0f, cos_x, sin_x,
      0.0f, -sin_x, cos_x
    };

    const SquareMatrix<3> rotation_y = {
      cos_y, 0.0f, sin_y,
      0.0f, 1.0f, 0.0f,
      -sin_y, 0.0f, cos_y
    };

    const SquareMatrix<3> rotation_z = {
      cos_z, sin_z, 0.0f,
      -sin_z, cos_z, 0.0f,
      0.0f,0.0f,1.0f
    };

    return scale * rotation_x * rotation_y * rotation_z;
  }

  [[nodiscard]] __host__ __device__ inline Affine to_affine(
    const ImageTranslation& translation,
    const Point<3>& point
  ) {
    const auto m = to_linear(translation);
    const Point<3> offset = translation.translations + point - m * point;

    return Affine{
      .matrix = {
        m[0],m[1],m[2], offset[0],
        m[3],m[4],m[5], offset[1],
        m[6],m[7],m[8], offset[2],
        0.0f,0.0f,0.0f, 1.0f,
      }
    };

  }


template<typename T>
struct VolumeDifference final {
  static __device__ __host__ T map_to(u64 global_index, const Volume<3, T>* volume_1, const Volume<3, T>* volume_2) noexcept {
    // ASSERT volumes ARE OF THE SAME SIZE, and each thread shouldn't assert that
    if (volume_1->elements() <= global_index){
      return identity();
    }
    T t;
    // This avoids underflow with unsigned numbers
    if constexpr (cuda::std::is_unsigned_v<T>){
      // This is a downcast of u64 to u32, but like u64 image values are fucking stupid
      t = __usad(volume_1->data[global_index], volume_2->data[global_index], 0u);
    } else {
      t = cuda::std::abs(volume_1->data[global_index] - volume_2->data[global_index]);
    }
    return t * t;
  }

  static __device__ __host__ T apply(const T& a, const T& b) noexcept {
    return a + b;
  }

  static __device__ __host__ bool equals(const T& a, const T& b) noexcept {
    return a == b;
  }

  static __device__ __host__ T identity() noexcept {
    return 0;
  }

  static __device__ __host__ T remove_volatile(volatile T& v) noexcept {
    T vv = v;
    return vv;
  }
};

/*
 *
 */
template<typename T>
__host__ dicomNodeError_t volume_difference_device(
    u64 elements, Volume<3, T>* device_volume_1, Volume<3, T>* device_volume_2, f32& out_difference) noexcept {
  return reduce_no_mem<8, VolumeDifference<T>, T>(
    elements,
    &out_difference,
    device_volume_1,
    device_volume_2
  );
}

template<typename T>
__host__ dicomNodeError_t volume_difference_device(
    DicomNodeRunner& runner,
    u64 elements,
    Volume<3, T>* device_volume_1,
    Volume<3, T>* device_volume_2,
    f32& out_difference
  ) noexcept {
  return reduce_no_mem<8, VolumeDifference<T>, T>(
    runner,
    elements,
    &out_difference,
    device_volume_1,
    device_volume_2
  );
}


/**
 * @brief Applies a ImageTranslation to a space producing a translated space
 * @tparam T - Datatype of the Image argument
 * @param image - Original image
 * @param translation
 * @param pivot
 * @return
 */
template<typename T>
constexpr Space<3> translate_space(
  const Image<3, T>& image,
  const ImageTranslation& translation,
  const Point<3>& pivot
) {
  Space space = image.space;

  space.basis = to_linear(translation) * image.space.basis;
  space.inverted_basis = space.basis.inverse();
  // A change of basis naturally changes the space of all points except the origin.
  // This statement fixes the origin to be the center of the extent - But
  // probably should be the center of mass.
  // If you omit this statement, then it would be the same a setting the pivot_index to be (0,0,0)
  // In other
  space.starting_point += (image.space.basis - space.basis) * pivot;
  space.starting_point += translation.translations;

  return space;
}

/** Interpolates the volume used for volume comparison in the registration.
 *
 * @tparam T The type of Image
 * @param runner DicomRunner used to allocate the source image, destination Image and out volume
 * @param host_source_image The volume where data is gathered from
 * @param translation A translation of the source image
 * @param pivot The point that the basis transformation should happen around.
 * @param host_destination_image The Space that the translated image should be interpolated to
 * @param out_volume The volume that is interpolated into
 * @return
 */
template<typename T>
__host__ dicomNodeError_t interpolate_for_registration(
  DicomNodeRunner& runner,
  Image<3, T> host_source_image, // SHALLOW COPY!
  const ImageTranslation& translation,
  const Point<3>& pivot,
  const Image<3, T>& host_destination_image,
  Volume<3, T>& out_volume
  ) {
  host_source_image.space = translate_space(host_source_image, translation, pivot);

  runner | [&]{
    return gpu_interpolation_linear(
      host_source_image,
      host_destination_image,
      out_volume.data
    );
  };

  return runner.error();
}

template<typename T>
struct OptimizerParam {
  ImageTranslation affine;
  T cost = cuda::std::numeric_limits<T>::max();

  // Cannot be const due to the fact that we don't return a const reference.
  OptimizerParam& compare(OptimizerParam& other) noexcept {
    return cost < other.cost ? *this : other;
  };
};


/** s
 *
 * @tparam T type of the Cost
 */
template<typename T, u32 MAX_ITERATIONS=250>
struct Optimizer {
  static constexpr u8 DIMENSIONS = 3;
  static constexpr u8 max_step_size_reductions = 4;
  static constexpr u32 max_iterations = MAX_ITERATIONS;

  OptimizerParam<T> best_params;
  ImageTranslation step_size {
      .scale = 0.05,
      .translations = Point<3>{8.0f,8.0f,8.0f},
      .rotations = {0.05f,0.05f,0.05f},
  };

  /**
   * @brief Number of Iteration that the optimization loop should run
   */
  u32 iterations = 0;
  u8 step_size_reductions = 0;

  explicit Optimizer(ImageTranslation initial, auto cost_function) {
    best_params.affine = initial;
    best_params.cost = cost_function(best_params);
  }

  T update_scaling(auto cost_function) {
    OptimizerParam positive_param = best_params;
    OptimizerParam negative_param = best_params;

    positive_param.affine.scale += step_size.scale;
    negative_param.affine.scale -= step_size.scale;

    positive_param.cost = cost_function(positive_param);
    negative_param.cost = cost_function(negative_param);

    best_params = best_params.compare(positive_param);
    best_params = best_params.compare(negative_param);

    return best_params.cost;
  }

  T update_translation(auto cost_function) {
    for (u8 dim = 0; dim < DIMENSIONS; dim++) {
      OptimizerParam positive_param = best_params;
      OptimizerParam negative_param = best_params;

      positive_param.affine.translations[dim] += step_size.translations[dim];
      negative_param.affine.translations[dim] -= step_size.translations[dim];

      positive_param.cost = cost_function(positive_param);
      negative_param.cost = cost_function(negative_param);

      best_params = best_params.compare(positive_param);
      best_params = best_params.compare(negative_param);
    }

    return best_params.cost;
  }

  T update_rotations(auto cost_function) {
    for (u8 dim = 0; dim < DIMENSIONS; dim++) {
      OptimizerParam positive_param = best_params;
      OptimizerParam negative_param = best_params;

      positive_param.affine.rotations[dim] += step_size.rotations[dim];
      negative_param.affine.rotations[dim] -= step_size.rotations[dim];

      positive_param.cost = cost_function(positive_param);
      negative_param.cost = cost_function(negative_param);

      best_params = best_params.compare(positive_param);
      best_params = best_params.compare(negative_param);
    }

    return best_params.cost;
  }

  void reduce_step_sizes() {
    step_size.translations = step_size.translations / 2.0f;
    step_size.scale /= 2.0f;
    for (u8 dim = 0; dim < 3; ++dim) {
      step_size.rotations[dim] = step_size.rotations[dim] / 2.0f;
    }

    step_size_reductions++;
  }

  T optimize(auto cost_function) {
    const f32 current_cost = best_params.cost;

    // Update translation update best_params, and therefore update the cost.
    if(update_translation(cost_function) < current_cost) {
      return best_params.cost;
    }

    if(update_scaling(cost_function) < current_cost) {
      return best_params.cost;
    }

    if (update_rotations(cost_function) < current_cost) {
      return best_params.cost;
    }

    reduce_step_sizes();

    return best_params.cost;
  }

  /**
   * Determines if the optimization loop should continue
   *
   * @example
   * while(optimizer.should_continue()){
   *  ... // Optimization loop
   * }
   * @return if you should continue the while loop
   */
  [[nodiscard]] bool should_continue() noexcept {
    return cost() > 0.0f && step_size_reductions < max_step_size_reductions && ++iterations < MAX_ITERATIONS;
  }

  [[nodiscard]] T cost() const noexcept {
    return best_params.cost;
  }
};

template<typename T>
std::tuple<dicomNodeError_t, Affine> register_to(
  Image<3, T>& host_source_image,
  Image<3, T>& host_target_image
) {
  Image<3,T> intermediate_image(
  host_target_image.space,
  Volume<3, T>{
    .data = nullptr,
    .m_extent = host_target_image.extent(),
    .default_value = 0
  }
);

  Volume<3, T>* device_source_volume = nullptr;
  Volume<3, T>* device_intermediate_volume = nullptr;

  auto free_used_memory = [&]() {
    free_device_memory(
      &intermediate_image.data(),
      &device_source_volume,
      &device_intermediate_volume
    );
  };

  DicomNodeRunner runner{[&](dicomNodeError_t error) {
    print_error(error);
    free_used_memory();
  }};
  // Initialization
  auto [source_cog_index] = runner | [&]() noexcept {
    return cudaMalloc(&intermediate_image.data(), intermediate_image.size());
  } | [&]() noexcept {
    return cudaMalloc(&device_intermediate_volume, sizeof(Volume<3, T>));
  } | [&]() noexcept {
    return cudaMalloc(&device_source_volume, sizeof(Volume<3, T>));
  } | [&]() noexcept {
    return cudaMemcpy(device_source_volume, &host_source_image.volume, sizeof(Volume<3, T>), cudaMemcpyDefault);
  } | [&]() noexcept {
    return cudaMemcpy(device_intermediate_volume, &intermediate_image.volume, sizeof(Volume<3, T>), cudaMemcpyDefault);
  } | [&]() noexcept {
    return CENTER_OF_GRAVITY::center_of_gravity_2(runner, host_source_image.volume);
  };

  const Point<3> source_cog = host_source_image.space.at_index(source_cog_index);

  auto [target_cog_index] = runner | [&]() noexcept {
    return CENTER_OF_GRAVITY::center_of_gravity_2(runner, host_target_image.volume);
  };

  const Point<3> target_cog = host_target_image.space.at_index(target_cog_index);

  auto cost_function = [&](const OptimizerParam<T>& params) {
    f32 cost = cuda::std::numeric_limits<f32>::max();
    runner | [&]() {
      return REGISTRATION::interpolate_for_registration(
        runner,
        host_target_image,
        params.affine,
        target_cog,
        host_source_image,
        intermediate_image.volume
      );
    } | [&]() -> dicomNodeError_t {
      return REGISTRATION::volume_difference_device(
        runner,
        intermediate_image.elements(),
        device_source_volume,
        device_intermediate_volume,
        cost
      );
    };
    return cost;
  };

  ImageTranslation initial {
    .translations = source_cog - target_cog
  };

  Optimizer<T> optimizer{initial, cost_function};

  while (runner.error() == SUCCESS && optimizer.should_continue()) {
    optimizer.optimize(cost_function);
  }

  runner | [&]() {
    free_used_memory();
    return SUCCESS;
  };

  return {
    runner.error(),
    to_affine(optimizer.best_params.affine, target_cog)
  };
}

}
