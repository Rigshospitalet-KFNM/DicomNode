#include"python_registration.cuh"

#include<iostream>
#include<tuple>

#include"../gpu_code/dicom_node_gpu.cuh"
#include"utilities.cuh"



std::tuple<dicomNodeError_t, python_array<f32>> registration(
  pybind11::object& p_destination_image,
  pybind11::object& p_source_image
){

  Image<3, f32> source_image;
  Image<3, f32> destination_image;

  DicomNodeRunner runner([&](const dicomNodeError_t error){
    print_error(error);

    free_image(&source_image);
    free_image(&destination_image);
  });

  auto [affine] = runner
      | [&](){
      return is_instance(p_destination_image, "dicomnode.math.image", "Image");
    } | [&](){
      return is_instance(p_source_image, "dicomnode.math.image", "Image");
    } | [&](){
      return load_image<f32>(&source_image, p_source_image);
    } | [&]() {
      return load_image<f32>(&destination_image, p_destination_image);
    } | [&](){
      return REGISTRATION::register_to<f32>(source_image, destination_image);
    };

    runner | [&](){
      return free_image(&source_image);
    } | [&](){
      return free_image(&destination_image);
    };

  pybind11::array_t<f32> out(16);

  std::memcpy(affine.matrix.points, out.data(), sizeof(f32) * 16);

  return {runner.error(), out};
}


void apply_registration_module(pybind11::module& m){
  const char* help_message = R"(
    This function registers a destination image to a source image
  )";

  pybind11::module registration_submodule = m.def_submodule(
    "registration"
  );

  registration_submodule.def("register", registration, help_message);
}