//
// Created by cjen0668 on 4/7/26.
//

#include "python_center_of_gravity.cuh"
#include <pybind11/numpy.h>

#include "../gpu_code/core/core.cuh"
#include "utilities.cuh"
#include "../gpu_code/center_of_gravity.cuh"

namespace {
  template<typename T>
  std::tuple<dicomNodeError_t, std::tuple<f32,f32,f32>> tpl_python_center_of_gravity(const pybind11::array_t<T>& python_array) {
    Volume<3, T> volume;

    Point<3> cog{-1.0f, -1.0f, -1.0f};

    DicomNodeRunner runner{[&]([[maybe_unused]] dicomNodeError_t error) {
      free_volume(&volume);
    }};

    runner | [&]() noexcept {
      return load_volume(&volume, python_array);
    } | [&]() noexcept {
      return CENTER_OF_GRAVITY::center_of_gravity<T>(volume, cog);
    } | [&]() noexcept {
      return free_volume(&volume);
    };

    return std::make_tuple(runner.error(), std::make_tuple(cog[0], cog[1], cog[2]));
}

  std::tuple<dicomNodeError_t, std::tuple<f32,f32,f32>> python_center_of_gravity(const pybind11::array& image) {
    const pybind11::dtype& image_dtype = image.dtype();

    if (image_dtype.is(pybind11::dtype::of<f32>())) {
      return tpl_python_center_of_gravity<f32>(image);
    }

    return std::make_tuple(dicomNodeError_t::INPUT_TYPE_ERROR, std::make_tuple(-1.0f,-1.0f, -1.0f));
  }


  std::tuple<dicomNodeError_t, std::tuple<f32,f32,f32>> python_center_of_gravity_2(const pybind11::array_t<f32>& array) {
    if (!array.dtype().is(pybind11::dtype::of<f32>())) {
      return std::make_tuple(dicomNodeError_t::INPUT_TYPE_ERROR, std::make_tuple(-1.0f,-1.0f, -1.0f));
    }

    Volume<3, f32> volume;

    DicomNodeRunner runner{[&](const dicomNodeError_t& error) {
      print_error(error);
      free_volume(&volume);
    }};

    auto [cog] = runner | [&]() noexcept {
      return load_volume<f32, 3>(&volume, array);
    } | [&]() noexcept {
      return CENTER_OF_GRAVITY::center_of_gravity_2(runner, volume);
    };

    runner | [&]() noexcept {
      return free_volume(&volume);
    };

    return {runner.error(), std::make_tuple(cog[0], cog[1], cog[2])};
  }
}

void apply_center_of_gravity_module(pybind11::module &m) {
  m.def("center_of_gravity", &python_center_of_gravity);
  m.def("center_of_gravity_2", &python_center_of_gravity_2);
}
