# Introduction

Welcome to the fucking jungle. Please read the GPU Programming Document from the
docs. I would also like to apologize for this code. It's my first non trivial
cuda/c++ project. So the structure of the project might be fucked, and I don't
really have a good sparing partner.

Some lingo:
 * An *N* dimensional extent is *N* positive whole numbers, which defines the
limits of the data stores.
 * An Image is a combination of an volume and a Space.
 * A Volume is N-dimensional extent which describes a GPU allocated continuous
 memory region which is inside of the Image.
 * A N-dimensional Space is a N dimensional starting point point and a N
 Dimensional basis.
 * A Texture is a volume, where the data is stored in texture memory

Rules:
* All classes must be default constructable with all zeroes!
* Make sure code compiles with older versions of cuda, I.E. cuda 12.9

I'm really not sure, there's much of a benefit to a non-unity build because 
most of the changes happens in the gpu code which  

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
* [python] - These are the 