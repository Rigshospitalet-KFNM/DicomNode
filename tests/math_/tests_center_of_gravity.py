# Standard Library
import timeit
from functools import reduce
from operator import mul
from statistics import NormalDist
from unittest import skipIf

# Third party modules
import numpy

# Dicomnode Imports
from dicomnode.math import CUDA, center_of_gravity, cpu_center_of_gravity
from tests.helpers.dicomnode_test_case import DicomnodeTestCase

class CenterOfGravityTestCase(DicomnodeTestCase):
  @skipIf(not CUDA, "You need GPU")
  def test_center_of_gravity_alignment_of_methods(self):
    x = 51
    y = 51
    z = 51

    shape = (z,y,x)

    data = numpy.empty(shape, dtype=numpy.float32)

    dist = NormalDist(25, 15)

    for gidx in range(reduce(mul,shape,1)):
      lx = gidx % x
      ly = (gidx // x) % y
      lz = gidx // (x * y)

      data[lz, ly, lx] = dist.pdf(lx) + dist.pdf(ly) + dist.pdf(lz)

    from dicomnode.math import _cuda

    result_center_of_gravity = center_of_gravity(data)
    result_cpu_center_of_gravity = cpu_center_of_gravity(data)
    status_code, result__cuda_center_of_gravity = _cuda.center_of_gravity(data)
    status_code_2, result__cuda_center_of_gravity_2 = _cuda.center_of_gravity_2(data)

    epsilon = 1e-5

    self.assertTrue(all(abs(numpy.array([25.0,25.0,25.0]) - result_center_of_gravity) < epsilon))
    self.assertTrue(all(abs(result_center_of_gravity - result_cpu_center_of_gravity) < epsilon))
    self.assertTrue(all(abs(result_center_of_gravity - result__cuda_center_of_gravity) < epsilon))
    self.assertTrue(all(abs(result_center_of_gravity - result__cuda_center_of_gravity_2) < epsilon))
