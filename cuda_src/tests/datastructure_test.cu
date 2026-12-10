#include<array>
#include<cuda/std/array>
#include<vector>

#include<gtest/gtest.h>

#include"../gpu_code/dicom_node_gpu.cuh"

#include"test_helper.cuh"

namespace TEST_EXTENT {
  TEST(EXTENT, FLAT_INDEX){
    Extent<3> extent {4,4,4};

    Index<3> i000{0,0,0};
    Index<3> i001{1,0,0};
    Index<3> i002{2,0,0};
    Index<3> i003{3,0,0};
    Index<3> i010{0,1,0};
    Index<3> i011{1,1,0};
    Index<3> i012{2,1,0};
    Index<3> i013{3,1,0};

    FlatIndex v000 = extent.flat_index(i000);
    FlatIndex v001 = extent.flat_index(i001);
    FlatIndex v002 = extent.flat_index(i002);
    FlatIndex v003 = extent.flat_index(i003);
    FlatIndex v010 = extent.flat_index(i010);
    FlatIndex v011 = extent.flat_index(i011);
    FlatIndex v012 = extent.flat_index(i012);
    FlatIndex v013 = extent.flat_index(i013);

    EXPECT_TRUE(v000.has_value());
    EXPECT_EQ(v000, 0);
    EXPECT_TRUE(v001.has_value());
    EXPECT_EQ(v001, 1);
    EXPECT_TRUE(v002.has_value());
    EXPECT_EQ(v002, 2);
    EXPECT_TRUE(v003.has_value());
    EXPECT_EQ(v003, 3);

    EXPECT_TRUE(v010.has_value());
    EXPECT_EQ(  v010, 4);
    EXPECT_TRUE(v011.has_value());
    EXPECT_EQ(  v011, 5);
    EXPECT_TRUE(v012.has_value());
    EXPECT_EQ(  v012, 6);
    EXPECT_TRUE(v013.has_value());
    EXPECT_EQ(  v013, 7);
  }

  TEST(EXTENT, ENVELOPING) {
    constexpr Extent<3> dummy_size{10,10,10};

    const dim3 envelope = get_envelope_grid<THREAD_BLOCK_3D>(dummy_size);

    EXPECT_EQ(envelope.x, 1);
    EXPECT_EQ(envelope.y, 2);
    EXPECT_EQ(envelope.z, 3);

    constexpr Extent<3> bigger_dummy_size{100,100,100};
    const dim3 bigger_envelope = get_envelope_grid<THREAD_BLOCK_3D>(bigger_dummy_size);

    EXPECT_EQ(bigger_envelope.x, 4);
    EXPECT_EQ(bigger_envelope.y, 13);
    EXPECT_EQ(bigger_envelope.z, 25);
  }

}


namespace TEST_IMAGE {

template<typename T>
__global__ void dummy_indexing(
    Image<3,T>* image,
    Index<3>* indicies,
    T* out,
    const size_t n
){
  u64 gid = get_gid();

  if(gid < n){
    out[gid] = image->volume.at(indicies[gid]);
  }
}

template<typename T, size_t N>
__global__ void dummy_indexing(
    Image<3,T>* image,
    cuda::std::array<Point<3>, N>* indicies,
    cuda::std::array<T, N>* out
){
  u64 gid = get_gid();

  cuda::std::array<Point<3>, N>& indicies_ = *indicies;
  cuda::std::array<T, N>& out_ = *out;

  if(gid < N){
    out_[gid] = image->volume.interpolate_at_index_point(indicies_[gid]);
  }
}

void check(cudaError_t error){
  if(error != cudaSuccess){
    std::cout << "THERE AN ERROR!\n";
  }
}

TEST(IMAGE, CUDA_INDEXING){
  constexpr size_t z = 3;
  constexpr size_t y = 4;
  constexpr size_t x = 3;

  constexpr Extent<3> extent(z,y,x);

  f32 data[ z * y * x ] = {
    10.0f, 30.0f, 40.0f,
    20.0f, 50.0f, 70.0f,
    310.0f, 130.0f, 240.0f,
    320.0f, 150.0f, 270.0f,

    110.0f, 130.0f, 140.0f,
    120.0f, 150.0f, 170.0f,
    10.0f, 30.0f, 40.0f,
    20.0f, 50.0f, 70.0f,

    -10.0f, 160.0f, -40.0f,
    -20.0f, 150.0f, -720.0f,
    -5.0f, 350.0f, 40.0f,
    -50.0f, -150.0f, -720.0f,
  };

  constexpr size_t data_size = extent.elements() * sizeof(f32);

  const Space<3> image_space {
    .starting_point = Point<3>{
      0.0f, 0.0f, 0.0f
    },

    .basis = SquareMatrix<3>{
      .points={
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
      }
    },
    .inverted_basis = SquareMatrix<3>{
      .points={
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
      },
    },
  };

  Image<3, f32> host_image{
    image_space, Volume<3, f32>{
      .data=nullptr,
      .m_extent=extent,
      .default_value=1.0f
    }
  };

  check(cudaMalloc(&(host_image.volume.data), data_size));
  check(cudaMemcpy(host_image.volume.data, data, data_size, cudaMemcpyDefault));

  constexpr u64 num_tests = 3;
  constexpr u64 index_size = num_tests * sizeof(Index<3>);
  constexpr u64 out_size = num_tests * sizeof(f32);

  Image<3,f32>* device_image = nullptr;
  check(cudaMalloc(&device_image, sizeof(Image<3,f32>)));
  check(cudaMemcpy(device_image, &host_image, sizeof(Image<3,f32>), cudaMemcpyDefault));

  std::array<Index<3>, num_tests> host_indicies{{
    Index<3>(0,0,0),
    Index<3>(2,2,1),
    Index<3>(2,3,1)
  }};

  Index<3>* dev_indicies = nullptr;
  f32* dev_outs = nullptr;

  check(cudaMalloc(&dev_indicies, index_size));
  check(cudaMemcpy(dev_indicies, host_indicies.data(), index_size, cudaMemcpyDefault));
  check(cudaMalloc(&dev_outs, out_size));

  dummy_indexing<f32><<<1, num_tests>>>(device_image, dev_indicies, dev_outs, num_tests);

  std::array<f32, num_tests> host_outs;

  check(cudaMemcpy(host_outs.data(), dev_outs, out_size, cudaMemcpyDefault));

  Volume<3, f32> host_volume{
    .data=data,
    .m_extent=extent,
    .default_value = 15.0
  };

  for(u8 i = 0; i < num_tests; i++){
    EXPECT_FLOAT_EQ(host_outs[i], host_volume.at(host_indicies[i]));
  }

  cudaFree(host_image.volume.data);
  cudaFree(device_image);
  cudaFree(dev_indicies);
  cudaFree(dev_outs);
}

TEST(IMAGE, CUDA_POINT_INDEXING){
  constexpr size_t z = 3;
  constexpr size_t y = 4;
  constexpr size_t x = 3;

  constexpr Extent<3> extent(z,y,x);

  f32 data[ z * y * x ] = {
    10.0f, 30.0f, 40.0f,
    20.0f, 50.0f, 70.0f,
    310.0f, 130.0f, 240.0f,
    320.0f, 150.0f, 270.0f,

    110.0f, 130.0f, 140.0f,
    120.0f, 150.0f, 170.0f,
    10.0f, 30.0f, 40.0f,
    20.0f, 50.0f, 70.0f,

    -10.0f, 160.0f, -40.0f,
    -20.0f, 150.0f, -720.0f,
    -5.0f, 350.0f, 40.0f,
    -50.0f, -150.0f, -720.0f,
  };

  constexpr u64 data_size = z * y * x * sizeof(f32);

  const Space<3> image_space {
    .starting_point = Point<3>{
      0.0f, 0.0f, 0.0f
    },

    .basis = SquareMatrix<3>{
      .points={
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
      }
    },
    .inverted_basis = SquareMatrix<3>{
      .points={
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
      },
    },
  };

  Image<3, f32> ghost_image{
    image_space, Volume<3, f32>{
      .data=nullptr,
      .m_extent=extent,
      .default_value=1.0f
    }
  };

  Image<3, f32> host_image{
    image_space, Volume<3, f32>{
      .data=data,
      .m_extent=extent,
      .default_value=1.0f
    }
  };

  check(cudaMalloc(&(ghost_image.volume.data), data_size));
  check(cudaMemcpy(ghost_image.volume.data, data, data_size, cudaMemcpyDefault));
  Image<3,f32>* device_image = nullptr;
  check(cudaMalloc(&device_image, sizeof(Image<3,f32>)));
  check(cudaMemcpy(device_image, &ghost_image, sizeof(Image<3,f32>), cudaMemcpyDefault));

  constexpr u64 num_tests = 4;

  cuda::std::array<Point<3>, num_tests> host_points{{
    {0.0f,0.0f,0.0f},
    {0.5f,0.0f,0.0f},
    {0.5f,0.5f,0.0f},
    {0.5f,0.5f,0.5f},
  }};

  EXPECT_FLOAT_EQ(host_image.volume.interpolate_at_index_point(host_points[0]), 10.0f);
  EXPECT_FLOAT_EQ(host_image.volume.interpolate_at_index_point(host_points[1]), 20.0f);
  EXPECT_FLOAT_EQ(host_image.volume.interpolate_at_index_point(host_points[2]), 27.5f);
  EXPECT_FLOAT_EQ(host_image.volume.interpolate_at_index_point(host_points[3]), 77.5f);


  constexpr u64 point_size = sizeof(cuda::std::array<Point<3>, num_tests>);
  constexpr u64 out_size = sizeof(cuda::std::array<f32, num_tests>);
  cuda::std::array<f32, num_tests>* dev_outs = nullptr;
  cuda::std::array<Point<3>, num_tests>* dev_points = nullptr;

  cudaMalloc(&dev_outs, out_size);
  cudaMalloc(&dev_points, point_size);
  cudaMemcpy(dev_points, host_points.data(), point_size, cudaMemcpyDefault);

  dummy_indexing<f32, num_tests><<<1, num_tests>>>(device_image, dev_points, dev_outs);

  cuda::std::array<f32, num_tests> host_outs;
  cudaMemcpy(host_outs.data(), dev_outs, out_size, cudaMemcpyDefault);

  EXPECT_FLOAT_EQ(host_outs[0], 10.0f);
  EXPECT_FLOAT_EQ(host_outs[1], 20.0f);
  EXPECT_FLOAT_EQ(host_outs[2], 27.5f);
  EXPECT_FLOAT_EQ(host_outs[3], 77.5f);

  cudaFree(ghost_image.volume.data);
  cudaFree(device_image);
  cudaFree(dev_outs);
  cudaFree(dev_points);
}


TEST(IMAGE, SUB_IMAGING_HOST) {
  constexpr static Extent<3> extent{5,5,5};

  auto data = []() {
    std::array<f32, extent.elements()> a;

    for (u32 i = 0; i < extent.elements(); i++) {
      a[i] = i / 25;
    }

    return a;
  }();

  const Space<3> space {
    .starting_point = {0.0,0.0,0.0},
    .basis = SquareMatrix<3>{
      .points={
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
      }
    },
    .inverted_basis = SquareMatrix<3>{
      .points={
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
      },
    },
  };

  Image<3, f32> image{
    space,
    Volume<3, f32>{
      .data=data.data(),
      .m_extent = extent,
      .default_value=-1.0f
    }
  };

  constexpr Extent<3> new_extent{4,3,2};
  Index<3> offset{1,1,1};
  std::array<f32, new_extent.elements()> new_data;

  Image<3, f32> new_image = sub_image(image, new_data.data(), new_extent, offset);
  Point<3> expected_point{1.0f, 1.0f, 1.0f};
  EXPECT_EQ(new_image.space.starting_point,expected_point);
  EXPECT_EQ(new_image.space.basis, image.space.basis);
  EXPECT_EQ(new_image.space.inverted_basis, image.space.inverted_basis);
  EXPECT_EQ(new_image.volume.m_extent, new_extent);

  for (u32 z = 0; z < new_extent.z(); z++) {
    for (u32 y = 0; y < new_extent.y(); y++) {
      for (u32 x = 0; x < new_extent.x(); x++) {
        Index<3> index{x,y,z};
        Point<3> point_in_destination = new_image.space.at_index(index);
        Point<3> point_in_og = image.space.at_index(index + offset);
        ASSERT_EQ(point_in_destination, point_in_og);
      }
    }
  }
}

}

namespace TEST_VOLUME {

TEST(VOLUME, SUB_VOLUME_HOST){
  constexpr static u32 z = 4;
  constexpr static u32 y = 4;
  constexpr static u32 x = 4;
  constexpr static Extent<3> extent{z,y,x};


  std::array<f32, extent.elements()> data = {{
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,

    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,

    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,

    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0
  }};

  const Volume<3, f32> og_volume{
    .data=data.data(),
    .m_extent=extent,
    .default_value=-1.0f
  };

  Extent<3> new_extent{2,2,2};
  Index<3> offset_index{1,1,1};
  std::array<f32, 8> result_data;

  auto the_sub_volume = sub_volume(
    og_volume,
    result_data.data(),
    new_extent,
    offset_index
  );

  EXPECT_FLOAT_EQ(result_data[0],1.0f);
  EXPECT_FLOAT_EQ(result_data[1],1.0f);
  EXPECT_FLOAT_EQ(result_data[2],1.0f);
  EXPECT_FLOAT_EQ(result_data[3],1.0f);

  EXPECT_FLOAT_EQ(result_data[4],2.0f);
  EXPECT_FLOAT_EQ(result_data[5],2.0f);
  EXPECT_FLOAT_EQ(result_data[6],2.0f);
  EXPECT_FLOAT_EQ(result_data[7],2.0f);
}


__global__ void sub_volume_gpu_kernel(Volume<3, f32> volume, f32* out, Extent<3> new_extent, Index<3> offset){
  Volume<3, f32> vol = sub_volume(
    volume, out, new_extent, offset
  );
  (void)vol;
}

TEST(VOLUME, SUB_VOLUME_GPU_SMALL){
  constexpr static u32 z = 4;
  constexpr static u32 y = 4;
  constexpr static u32 x = 4;
  constexpr static Extent<3> extent{z,y,x};


  std::array<f32, extent.elements()> data = {{
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,

    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,

    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,

    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0
  }};

  Volume<3, f32> og_volume{
    .data=data.data(),
    .m_extent=extent,
    .default_value=-1.0f
  };


  Volume<3, f32> ghost_volume{
    .data=nullptr,
    .m_extent=extent,
    .default_value=-1.0f
  };

  CUDA_CHECK(cudaMalloc(&(ghost_volume.data), sizeof(f32) * extent.elements()));
  CUDA_CHECK(cudaMemcpy(ghost_volume.data, data.data(), sizeof(f32) * extent.elements(), cudaMemcpyDefault));

  f32* dev_out_pointer = nullptr;
  Extent<3> new_extent{2,2,2};
  Index<3> offset{1,1,1};

  const u64 out_size = sizeof(f32) * new_extent.elements();
  CUDA_CHECK(cudaMalloc(&dev_out_pointer, out_size));

  sub_volume_gpu_kernel<<<1, 1024>>>(ghost_volume, dev_out_pointer, new_extent, offset);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());

  std::vector<f32> host_out(new_extent.elements());

  CUDA_CHECK(cudaMemcpy(
    host_out.data(),
    dev_out_pointer,
    out_size,
    cudaMemcpyDefault
  ));

  EXPECT_FLOAT_EQ(host_out[0],1.0f);
  EXPECT_FLOAT_EQ(host_out[1],1.0f);
  EXPECT_FLOAT_EQ(host_out[2],1.0f);
  EXPECT_FLOAT_EQ(host_out[3],1.0f);

  EXPECT_FLOAT_EQ(host_out[4],2.0f);
  EXPECT_FLOAT_EQ(host_out[5],2.0f);
  EXPECT_FLOAT_EQ(host_out[6],2.0f);
  EXPECT_FLOAT_EQ(host_out[7],2.0f);

  cudaFree(ghost_volume.data);
  cudaFree(dev_out_pointer);
}

TEST(VOLUME, SUB_VOLUME_GPU_SMALL_OUTSIDE){
  constexpr static u32 z = 4;
  constexpr static u32 y = 4;
  constexpr static u32 x = 4;
  constexpr static Extent<3> extent{z,y,x};


  std::array<f32, extent.elements()> data = {{
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,

    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,

    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,

    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0
  }};

  Volume<3, f32> og_volume{
    .data=data.data(),
    .m_extent=extent,
    .default_value=-1.0f
  };


  Volume<3, f32> ghost_volume{
    .data=nullptr,
    .m_extent=extent,
    .default_value=-1.0f
  };

  CUDA_CHECK(cudaMalloc(&(ghost_volume.data), sizeof(f32) * extent.elements()));
  CUDA_CHECK(cudaMemcpy(ghost_volume.data, data.data(), sizeof(f32) * extent.elements(), cudaMemcpyDefault));

  f32* dev_out_pointer = nullptr;
  Extent<3> new_extent{2,2,2};
  Index<3> offset{3,3,3};

  const u64 out_size = sizeof(f32) * new_extent.elements();
  CUDA_CHECK(cudaMalloc(&dev_out_pointer, out_size));

  sub_volume_gpu_kernel<<<1, 1024>>>(ghost_volume, dev_out_pointer, new_extent, offset);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());

  std::vector<f32> host_out(new_extent.elements());

  CUDA_CHECK(cudaMemcpy(
    host_out.data(),
    dev_out_pointer,
    out_size,
    cudaMemcpyDefault
  ));

  EXPECT_FLOAT_EQ(host_out[0],3.0f);
  EXPECT_FLOAT_EQ(host_out[1],-1.0f);
  EXPECT_FLOAT_EQ(host_out[2],-1.0f);
  EXPECT_FLOAT_EQ(host_out[3],-1.0f);

  EXPECT_FLOAT_EQ(host_out[4],-1.0f);
  EXPECT_FLOAT_EQ(host_out[5],-1.0f);
  EXPECT_FLOAT_EQ(host_out[6],-1.0f);
  EXPECT_FLOAT_EQ(host_out[7],-1.0f);

  cudaFree(ghost_volume.data);
  cudaFree(dev_out_pointer);
}

constexpr static u32 BOXES = 8;

constexpr __device__ static Extent<3> extent_64{64,64,64};
constexpr __device__ static Extent<3> extent_10{10,10,10};
constexpr __device__ static cuda::std::array<Index<3>, BOXES> offsetIndexes{
  Index<3>{10,10,10},
  Index<3>{40,10,10},
  Index<3>{10,40,10},
  Index<3>{40,40,10},
  Index<3>{10,10,40},
  Index<3>{40,10,40},
  Index<3>{10,40,40},
  Index<3>{40,40,40},
};

__global__ static void SUB_VOLUME_GPU_LARGER_THAN_THREAD_BLOCK_KERNEL(
  Volume<3, f32> sourceVolume,
  cuda::std::array<Volume<3, f32>, BOXES>* sub_volumes_ptr,
  cuda::std::array<f32*, BOXES>* sub_volume_data_ptrs_ptr
) {
  cuda::std::array<Volume<3, f32>, BOXES>& sub_volumes = *sub_volumes_ptr;
  cuda::std::array<f32*, BOXES>& sub_volume_data_ptrs = *sub_volume_data_ptrs_ptr;

  if (blockIdx.x >= BOXES) {
    return;
  }

  sub_volumes[blockIdx.x] = sub_volume<f32>(
    sourceVolume,
    sub_volume_data_ptrs[blockIdx.x],
    extent_10,
    offsetIndexes[blockIdx.x]
  );
}

TEST(VOLUME, SUB_VOLUME_GPU_LARGER_THAN_THREAD_BLOCK) {
  const auto data_ptr = std::make_unique<cuda::std::array<f32, extent_64.elements()>>();
  auto& data = *data_ptr;

  constexpr static Bound lo{.lower = 10, .upper = 20};
  constexpr static Bound hi{.lower = 40, .upper = 50};

  // Create 8 smaller boxes with 1,2,3,... in values inside of the big box
  for (i32 i = 0; i < BOXES; ++i) {
    apply_bound(data, extent_64, {.bounds = {i & 1 ? hi : lo, i & 2 ? hi : lo, i & 4 ? hi : lo},
    .value = static_cast<f32>(i + 1)});
  }

  // Host Setup
  const Volume<3, f32> host_volume{
    .data=data.data(),
    .m_extent=extent_64,
    .default_value=-1.0f
  };

  constexpr static u32 index_low = 10;
  constexpr static u32 index_high = 40;

  const auto sub_data_ptr = std::make_unique<cuda::std::array<cuda::std::array<f32, extent_10.elements()>, BOXES>>();
  auto& sub_data = *sub_data_ptr;
  cuda::std::array<Volume<3, f32>, BOXES> sub_volumes = {};
  for (i32 i = 0; i < BOXES; ++i) {
    sub_volumes[i] = sub_volume(
      host_volume,
      sub_data[i].data(),
      extent_10,
      Index<3>(
        i & 1 ? index_high : index_low,
        i & 2 ? index_high : index_low,
        i & 4 ? index_high : index_low
      )
    );
  }

  auto sum_host_volume = [](const Volume<3, f32>& volume) -> f32 {
    f32 sum = 0.0f;

    for (u64 i = 0; i < volume.elements(); ++i) {
      sum += volume.data[i];
    }

    return sum;
  };

  cuda::std::array<f32,BOXES> expected {
    1000.0f,
    2000.0f,
    3000.0f,
    4000.0f,
    5000.0f,
    6000.0f,
    7000.0f,
    8000.0f,
  };

  for (i32 i = 0; i < BOXES; ++i) {
    EXPECT_FLOAT_EQ(sum_host_volume(sub_volumes[i]), expected[i]);
  }

  Volume<3, f32> volume{
    .m_extent = extent_64,
    .default_value = -1.0f
  };

  // Initialize GPU Memory - Note we just want to pass a couple of points
  cudaMalloc(&volume.data, volume.size());
  cudaMemcpy(volume.data, data.data(), volume.size(), cudaMemcpyDefault);

  cuda::std::array<Volume<3, f32>, BOXES>* device_volumes = nullptr;
  cudaMallocManaged(&device_volumes, sizeof(cuda::std::array<Volume<3, f32>, BOXES>));

  cuda::std::array<f32*, BOXES>* device_data = nullptr;
  cudaMallocManaged(&device_data, sizeof(cuda::std::array<f32*, BOXES>));
  for (u8 i = 0; i < BOXES; ++i) {
    auto& data_ptr = device_data[0][i];
    cudaMallocManaged(&data_ptr, sizeof(f32) * extent_10.elements());
  }

  SUB_VOLUME_GPU_LARGER_THAN_THREAD_BLOCK_KERNEL<<<128, BOXES>>>(volume, device_volumes,device_data);
  cudaDeviceSynchronize();

  for (i32 i = 0; i < BOXES; ++i) {
    EXPECT_FLOAT_EQ(sum_host_volume(device_volumes[0][i]), expected[i]);
  }

  cudaFree(volume.data);
  cudaFree(device_volumes);

  for (const auto& device_data_ptr : *device_data) {
    cudaFree(device_data_ptr);
  }
  cudaFree(device_data);
}


} // End of name space TEST_VOLUME

TEST(TEST_HELPER, CREATE_BLANK_ARRAY) {
  constexpr u64 array_length = 3 * 3 * 3;
  constexpr cuda::std::array<i32, array_length> blank_array = create_blank_array<i32, array_length>();

  for (const i32& i : blank_array) {
    EXPECT_EQ(i, 0);
  }
}

TEST(TEST_HELPER, CREATE_ARRAY_WITH_BLOCK) {
  constexpr Extent<3> extent{4,4,4};
  constexpr ArrayDataBlock<i32, 3> bounds {

      .bounds = {
        Bound{.lower = 1, .upper = 2},
        Bound{.lower = 1, .upper = 2},
        Bound{.lower = 1, .upper = 2},
      },
      .value = 1,
    };
  cuda::std::array<i32, extent.elements()> data = create_blank_array<i32, extent.elements()>();
  apply_bound(data, extent, bounds);

  constexpr cuda::std::array<i32, extent.elements()> expected_data = {

      0,0,0,0,
      0,0,0,0,
      0,0,0,0,
      0,0,0,0,

      0,0,0,0,
      0,1,1,0,
      0,1,1,0,
      0,0,0,0,

      0,0,0,0,
      0,1,1,0,
      0,1,1,0,
      0,0,0,0,

      0,0,0,0,
      0,0,0,0,
      0,0,0,0,
      0,0,0,0

  };

  for (u64 i = 0; i < extent.elements(); ++i) {
    EXPECT_EQ(data[i], expected_data[i]);
  }
}
