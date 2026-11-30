#pragma once

#include"core/core.cuh"

namespace INTERPOLATION {
  template<typename T>
  __global__ void kernel_interpolation_linear(
    const Texture<3, T>* src_image,
    const Image<3, T>* destination_image,
    T* destination_data
  ){
    const Texture<3, T>& texture = *src_image;

    const u64 gid = get_gid();

    if(gid < destination_image->elements()){
      const Index<3> index = destination_image->volume.extent().from_flat_index(gid);
      const Point<3> point = destination_image->space.at_index(index);
      destination_data[gid] = texture(point);
    }
  }

  template<typename T>
  __global__ void kernel_interpolation_linear(
    const Image<3, T>* src_image,
    const Image<3, T>* destination_image,
    T* destination_data
  ) {

    const size_t destination_elements = destination_image->elements();
    const u64 gid = get_gid();

    if (gid < destination_elements) {
      const Index<3> gid_index = destination_image->extent().from_flat_index(gid);
      const Point<3> point_in_destination_space = destination_image->space.at_index(gid_index);
      const Point<3> point_in_source_space = src_image->space.interpolate_point(point_in_destination_space);
      destination_data[gid] = src_image->volume.interpolate_at_index_point(point_in_source_space);
    }
  }

  template<typename T>
  __global__ void kernel_interpolation_linear_blocked(
    const Image<3, T>* src_image,
    const Image<3, T>* destination_image,
    T* destination_data
  ) {
    const Index<3> global_index = get_gidx();
    const FlatIndex gid = destination_image->extent().flat_index(global_index);

    if (gid.has_value()) {
      const Point<3> point_in_destination_space = destination_image->space.at_index(global_index);
      const Point<3> point_in_source_space = src_image->space.interpolate_point(point_in_destination_space);
      destination_data[gid] = src_image->volume.interpolate_at_index_point(point_in_source_space);
    }
  }

  template<typename T>
  __global__ void kernel_interpolation_linear_shared(
    const Image<3, T>* src_image,
    const Image<3, T>* destination_image,
    T* destination_data
  ) {
    // Just for my sanity
    const Image<3,T>& source_image = *src_image;

    constexpr Extent<3> shared_extent{THREAD_BLOCK_3D.z + 1, THREAD_BLOCK_3D.y + 1, THREAD_BLOCK_3D.x + 1 };
    __shared__ T shared_image_ptr[(THREAD_BLOCK_3D.x + 1)*(THREAD_BLOCK_3D.y + 1)*(THREAD_BLOCK_3D.z + 1)];
    const Index<3> offset_index{
      blockDim.x * blockIdx.x,
      blockDim.y * blockIdx.y,
      blockDim.z * blockIdx.z,
    };

    Image<3, T> shared_image = sub_image<T>(
      source_image,
      shared_image_ptr,
      shared_extent,
      offset_index
    );

    FlatIndex flat_global_index = destination_image->extent().flat_index(get_gidx());
    if (flat_global_index.has_value()) {
      const Point<3> point_in_source_space = shared_image.space.interpolate_point(destination_image->space.at_index(get_gidx()));
      destination_data[flat_global_index] = shared_image.volume.interpolate_at_index_point(point_in_source_space);
    }
  }

  struct InterpolationIntermediateCalculation {
    SquareMatrix<3> composed_basis;
    Point<3> composed_offset;
  };

  template<typename T>
  __global__ void kernel_interpolation_linear_cheating(
    const Volume<3, T> source_volume,
    const Extent<3> destination_extent,
    const InterpolationIntermediateCalculation cheats,
    T* destination_data
  ) {
    
    const Index<3> global_index = get_gidx();
    FlatIndex flat_global_index = destination_extent.flat_index(global_index);
    if (flat_global_index.has_value()) {
      const Point<3> index_point = Point<3>{global_index.x() , global_index.y(), global_index.z() };
      destination_data[flat_global_index] = source_volume.interpolate_at_index_point(index_point * cheats.composed_basis + cheats.composed_offset);
    }
  }

  template<typename T>
  __global__ void kernel_interpolation_linear_shared_cheating(
    const Volume<3, T> data_providing_volume,
    const Extent<3> destination_extent,
    const InterpolationIntermediateCalculation cheats,
    T* destination_data
  ) {

    constexpr Extent<3> shared_extent{THREAD_BLOCK_3D.z + 1, THREAD_BLOCK_3D.y + 1, THREAD_BLOCK_3D.x + 1 };
    __shared__ T shared_image_ptr[(THREAD_BLOCK_3D.x + 1)*(THREAD_BLOCK_3D.y + 1)*(THREAD_BLOCK_3D.z + 1)];
    const Index<3> offset_index{
      blockDim.x * blockIdx.x,
      blockDim.y * blockIdx.y,
      blockDim.z * blockIdx.z,
    };

    Volume<3, T> shared_volume = sub_volume<T>(
      data_providing_volume,
      shared_image_ptr,
      shared_extent,
      offset_index
    );


    const Index<3> global_index = get_gidx();
    FlatIndex flat_global_index = destination_extent.flat_index(global_index);
    if (flat_global_index.has_value()) {
      const Point<3> index_point = Point<3>{global_index.x() , global_index.y(), global_index.z() };
      const Point<3> mapped_point = ((index_point * cheats.composed_basis) + cheats.composed_offset) - Point<3>(offset_index);
      destination_data[flat_global_index] = shared_volume.interpolate_at_index_point(mapped_point);
    }
  }
}



template<typename T>
dicomNodeError_t gpu_interpolation_linear(
  const Texture<3, T>* device_texture,
  const Image<3, T>& host_destination_image,
  T* device_out_data
){
  Image<3, T>* device_destination_image = nullptr;

  constexpr size_t THREADS = 1024;

  DicomNodeRunner runner{[&]([[maybe_unused]] dicomNodeError_t _){
    free_device_memory(&device_destination_image);
  }};

  runner
    | [&](){ return cudaMalloc(&device_destination_image, sizeof(Image<3, T>));}
    | [&](){ return cudaMemcpy(device_destination_image, &host_destination_image, sizeof(Image<3,T>), cudaMemcpyDefault);}
    | [&](){
      const u32 block_count = envelope_length<THREADS>(host_destination_image.elements());
      INTERPOLATION::kernel_interpolation_linear<T><<<block_count, THREADS>>>(
        device_texture,
        device_destination_image,
        device_out_data
      );
      return cudaGetLastError();
    }
    | [&](){
      free_device_memory(&device_destination_image);
      return dicomNodeError_t::SUCCESS;
    };

  return runner.error();
}

template<typename T>
dicomNodeError_t gpu_interpolation_linear(
  const Image<3, T>& host_source_image,
  const Image<3, T>& host_destination_image,
  T* device_out_data
){

  constexpr u64 THREADS = 1024;

  Image<3, T>* device_source_image = nullptr;
  Image<3, T>* device_destination_image = nullptr;

  DicomNodeRunner runner{[&](const dicomNodeError_t error){
    print_error(error);
    free_device_memory(&device_destination_image, &device_source_image);
  }};

  runner
    | [&]() noexcept { return cudaMalloc(&device_source_image, sizeof(Image<3, T>)); }
    | [&]() noexcept { return cudaMalloc(&device_destination_image, sizeof(Image<3, T>));}
    | [&]() noexcept { return cudaMemcpy(device_source_image, &host_source_image, sizeof(Image<3, T>), cudaMemcpyDefault);}
    | [&]() noexcept { return cudaMemcpy(device_destination_image, &host_destination_image, sizeof(Image<3, T>), cudaMemcpyDefault);}
    | [&]() noexcept {
      const u32 block_count = envelope_length<THREADS>(host_destination_image.elements());
      INTERPOLATION::kernel_interpolation_linear<T><<<block_count, THREADS>>>(
        device_source_image,
        device_destination_image,
        device_out_data
      );
      return cudaGetLastError();
    } | [&](){
      free_device_memory(&device_destination_image, &device_source_image);
      return dicomNodeError_t::SUCCESS;
    };

  return runner.error();
}

template<typename T, auto Kernel>
dicomNodeError_t gpu_interpolation_linear_t(
  const Image<3, T>& host_source_image,
  const Image<3, T>& host_destination_image,
  T* device_out_data
) {
  Image<3, T>* device_source_image = nullptr;
  Image<3, T>* device_destination_image = nullptr;

  DicomNodeRunner runner{[&](const dicomNodeError_t error) noexcept {
    print_error(error);
    free_device_memory(&device_destination_image, &device_source_image);
  }};

  runner
  | [&]() noexcept { return cudaMalloc(&device_source_image, sizeof(Image<3, T>)); }
  | [&]() noexcept { return cudaMalloc(&device_destination_image, sizeof(Image<3, T>));}
  | [&]() noexcept { return cudaMemcpy(device_source_image, &host_source_image, sizeof(Image<3, T>), cudaMemcpyDefault);}
  | [&]() noexcept { return cudaMemcpy(device_destination_image, &host_destination_image, sizeof(Image<3, T>), cudaMemcpyDefault);}
  | [&]() noexcept {
    const dim3 envelope_grid = get_envelope_grid<THREAD_BLOCK_3d_SMALLER>(host_destination_image.extent());
    Kernel<<<envelope_grid, THREAD_BLOCK_3d_SMALLER>>>(
      device_source_image,
      device_destination_image,
      device_out_data
    );

    return cudaGetLastError();
  } | [&]() noexcept {
    free_device_memory(&device_destination_image, &device_source_image);
    return dicomNodeError_t::SUCCESS;
  };
  return runner.error();
}

template<typename T>
dicomNodeError_t gpu_interpolation_linear_cheating(
  const Image<3, T>& host_source_image,
  const Image<3, T>& host_destination_image,
  T* device_out_data
) {
  Image<3, T>* device_source_image = nullptr;
  Image<3, T>* device_destination_image = nullptr;

  INTERPOLATION::InterpolationIntermediateCalculation intermediate {
    .composed_basis = host_destination_image.space.basis * host_source_image.space.inverted_basis,
    .composed_offset = (host_destination_image.space.starting_point - host_source_image.space.starting_point) * host_source_image.space.inverted_basis
  };

  DicomNodeRunner runner{[&](const dicomNodeError_t error){
    print_error(error);
    free_device_memory(&device_destination_image, &device_source_image);
  }};

  runner
  | [&](){ return cudaMalloc(&device_source_image, sizeof(Image<3, T>)); }
  | [&](){ return cudaMalloc(&device_destination_image, sizeof(Image<3, T>));}
  | [&](){ return cudaMemcpy(device_source_image, &host_source_image, sizeof(Image<3, T>), cudaMemcpyDefault);}
  | [&](){ return cudaMemcpy(device_destination_image, &host_destination_image, sizeof(Image<3, T>), cudaMemcpyDefault);}
  | [&](){
    const dim3 envelope_grid = get_envelope_grid<THREAD_BLOCK_3D>(host_destination_image.extent());
    INTERPOLATION::kernel_interpolation_linear_cheating<<<envelope_grid, THREAD_BLOCK_3D>>>(
      host_source_image.volume,
      host_destination_image.extent(),
      intermediate,
      device_out_data
    );

    return cudaGetLastError();
  } | [&](){
    free_device_memory(&device_destination_image, &device_source_image);
    return dicomNodeError_t::SUCCESS;
  };
  return runner.error();
}

template<typename T>
dicomNodeError_t gpu_interpolation_linear_shared_cheating(
  const Image<3, T>& host_source_image,
  const Image<3, T>& host_destination_image,
  T* device_out_data
) {
  Image<3, T>* device_source_image = nullptr;
  Image<3, T>* device_destination_image = nullptr;

  INTERPOLATION::InterpolationIntermediateCalculation intermediate {
    .composed_basis = host_destination_image.space.basis * host_source_image.space.inverted_basis,
    .composed_offset = (host_destination_image.space.starting_point - host_source_image.space.starting_point) * host_source_image.space.inverted_basis
  };

  DicomNodeRunner runner{[&](const dicomNodeError_t error){
    print_error(error);
    free_device_memory(&device_destination_image, &device_source_image);
  }};

  runner
  | [&](){ return cudaMalloc(&device_source_image, sizeof(Image<3, T>)); }
  | [&](){ return cudaMalloc(&device_destination_image, sizeof(Image<3, T>));}
  | [&](){ return cudaMemcpy(device_source_image, &host_source_image, sizeof(Image<3, T>), cudaMemcpyDefault);}
  | [&](){ return cudaMemcpy(device_destination_image, &host_destination_image, sizeof(Image<3, T>), cudaMemcpyDefault);}
  | [&](){
    const dim3 envelope_grid = get_envelope_grid<THREAD_BLOCK_3D>(host_destination_image.extent());
    INTERPOLATION::kernel_interpolation_linear_shared_cheating<<<envelope_grid, THREAD_BLOCK_3D>>>(
      host_source_image.volume,
      host_destination_image.extent(),
      intermediate,
      device_out_data
    );

    return cudaGetLastError();
  } | [&](){
    free_device_memory(&device_destination_image, &device_source_image);
    return dicomNodeError_t::SUCCESS;
  };
  return runner.error();
}
