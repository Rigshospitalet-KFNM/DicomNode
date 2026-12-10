# Introduction

Welcome to the fucking jungle. Please read the GPU Programming Document from the
docs. I would also like to apologize for this code. It's my first non-trivial
cuda/c++ project. So the structure of the project might be fucked, and I don't
really have a good sparing partner. This is a living project, that I assume 
nobody will actually use.

Some lingo:
 * An *N* dimensional extent is *N* positive whole numbers, which defines the
limits of the data stores. In math lingo this is called a domain, while in cuda
it's called an extent. So avoid too much confusing, I went with the cuda term. 
 * An Image is a combination of a volume and a Space.
 * A Volume is N-dimensional extent which describes a GPU allocated continuous
 memory region which is inside of the Image.
 * An N-dimensional Space is an N dimensional starting point and an N
 Dimensional basis.
 * A Texture is a volume, where the data is stored in texture memory. Note that
Nvidia have "deprecated" textures. Understood as in there used to be dedicated
hardware for these methods: 
 * A size method returns the relevant size in bytes, for the number of elements
 use the "elements" method.

Rules:
* All classes must be default constructable with all zeroes!
* Make sure code compiles with older versions of cuda, I.E. cuda 12.9

Guidelines:
* No exceptions
* Args to all functions should be objects defined by Dicomnode.
* Leave every commit, such that the code compiles at least.

I'm really not sure, there's much of a benefit to a non-unity build because 
most of the changes happens in the gpu code which are imported by all modules
causing a full recompile every single time.

## Artefact

The goal of this directory is to produce a "shared library" that a python 
process can call into and do something faster, than other shared libraries
due to the fact that we can utilize the GPU in cuda.

This library assumes that the Python code in src/ is available, and in general
it should be a smell if you can call an entry function with an object defined
outside Dicomnode. This is to retain as much ownership as possible.

The product is an object that you would use in Python like this:

```python
try:
    from dicomnode.math import _cuda # this might not have been build
    CUDA = True
except ImportError:
    CUDA = False

def foo(*args, **kwargs):
    if CUDA:
        return _cuda.foo(*args, **kwargs)
    else:
        return _cpp.foo(*args, **kwargs)
```

The cpp_src is to provide an equivalent API to the cuda call, that can be 
called instead of this library if the device running the code doesn't have
an Nvidia GPU.

## Files and Directories in cuda_src

* [cmake] - directory for holding extra CMake code - This is mainly for 
selecting a version of gcc, since I have a 16 installed locally some places and
nvcc can only handle up 15.
* [gpu_code] - A header only library without any reference to python, pybind or
python. Inside of this directory is the core directory. Any file in core should
be assumed to always been included in all build.
* [python_entry_point.cu] - This is translation unit for building the python 
extension. It should just be single function that builds the python module by 
calling functions from other   
* [python] - These are shared libraries that form the submodules and methods of
produced python module. There should be a foo.cu / foo.cuh file and the header
should only expose 1 method that the python_entry_point should call.
* [tests] - Test files build with Google tests. These are intended to be 
internal to the cuda code and should therefore not depend on pybind. For those
test I refer you to the python functions. 