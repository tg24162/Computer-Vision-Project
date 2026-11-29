## Purpose of the project
In the project, we do 3D reconstruction from several 2D images around a building using SfM and MVS with COLMAP as the baseline reference.
The goal was to prepare a custom 2D-to-3D reconstruction pipeline and compare its results with COLMAP, a popular photogrammetric software used for 3D reconstruction. It uses 2 main components: Structure from Motion (SfM) and Multi-view Stereo (MVS)

SfM estimates camera positions relative to the object of interest and a 3D sparse point cloud of the object itself. It does so by exploiting the geometry from within the overlapping images. \
MVS is the next stage which generates a dense point cloud and then generates a mesh.

## What I have done
Instead of doing everything from scratch, I used the output of COLMAP's SfM instead of implementing my own and then tried to implement custom Plane Sweep MVS and compare it to the COLMAP's PatchMatch Stereo output. Of course, mine was very bad but I learnt that I need to learn a lot of math in order to truly understand this amazing workflow.

## Quick glance at the results
Before we proceed, it's better to quickly see what results we will arrive at.
1. **SfM output** - Same for COLMAP & custom implementation. Red camera poses and the sparse point cloud. Go [here](https://github.com/tg24162/Computer-Vision-Project/blob/main/COLMAP_outputs/sfm/colmap_sfm_output.png).
2. **COLMAP mesh** - Our benchmark. Go [here](https://github.com/tg24162/Computer-Vision-Project/tree/main/COLMAP_outputs/mvs).
3. **Custom mesh** - My output. Go [here](https://github.com/tg24162/Computer-Vision-Project/blob/main/results/mesh_and_metrics/poisson_mesh_in_COLMAP.png).

As can be clearly seen, the custom pathway produced a really bloby and uneven mesh whereas COLMAP mesh almost looks real. This is due to the fact that my custom mesh contains only ~138K vertices and ~273K faces as opposed to ~14M vertices and ~28M faces in the COLMAP mesh.

## Environment used to produce this repo's results
- OS - Windows 11
- dGPU - NVIDIA GeForce RTX 4060
- Python version - 3.13.5
- PyTorch version - 2.7.1+cu126

## Dataset
Download [south-building.zip](https://colmap.github.io/datasets.html) and unzip it.

## Setup
- [Install COLMAP](https://colmap.github.io/#install-colmap). Installing CUDA version is preferred. If on Windows, copy the path where `COLMAP.bat ` exists and add it as a path environment variable so that we can access COLMAP in terminal too when required. To open GUI, just run the `bat` file.
- a

