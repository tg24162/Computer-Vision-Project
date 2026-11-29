## Purpose of the project
In the project, we do 3D reconstruction from several 2D images around a building using SfM and MVS with COLMAP as the baseline reference.
The goal was to prepare a custom 2D-to-3D reconstruction pipeline and compare its results with COLMAP, a popular photogrammetric software used for 3D reconstruction. It uses 2 main components: Structure from Motion (SfM) and Multi-view Stereo (MVS)

SfM estimates camera positions relative to the object of interest and a 3D sparse point cloud of the object itself. It does so by exploiting the geometry from within the overlapping images. \
MVS is the next stage which generates a dense point cloud and then generates a mesh.

## What I have done
Instead of doing everything from scratch, I used the output of COLMAP's SfM instead of implementing my own and then tried to implement custom Plane Sweep MVS and compare it to the COLMAP's PatchMatch Stereo output. Of course, mine was very bad but I learnt that I need to learn a lot of math in order to truly understand this amazing workflow.
It is no doubt that AI was used in a substantial amount to generate and understand code, but it required multiple iterations of trial and errors for the code to work and to generate some valuable output.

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
- [Install COLMAP](https://colmap.github.io/#install-colmap). Installing CUDA version is preferred. If on Windows, copy the path where `COLMAP.bat` exists and add it as a path environment variable so that we can access COLMAP in terminal too when required. To open GUI, just run the `bat` file.
- Make sure you have a dedicated GPU on your machine. It is required to run the dense reconstruction stages of both the pipelines. If you don't have one, make sure to keep a few hours idle just to see the output!
- Make a folder where you want to keep the project. Put the above two `.py` files and `requirements.txt` in that folder. Run `pip install -r requirements.txt`. Do make sure that you are using the exact version of PyTorch as mentioned above.

## Generating camera poses and sparse/dense point cloud
1. Open COLMAP
2. Click on `Reconstruction > Automatic Reconstruction` from the menu at top. This will open a window. Create a folder where you want to keep the COLMAP outputs and select it as the "workspace" folder. Select the `south-building/images/` folder as the images folder. Tick "Sparse model" and "Dense model" boxes and then click Run.
3. Wait for 1.5 hours if you have a GPU and for longer if you don't.
4. The sparse point cloud along with camera estimates will be generated under `[workspace_folder]/sparse/0/`.
5. The dense point cloud will be `[workspace_folder]/dense/0/fused.ply`.
6. The mesh will be `[workspace_folder]/dense/0/meshed-poisson.ply`.

Though upon completion, COLMAP shows the final mesh automatically, still in order to import these afresh follow these steps:
- For sparse point cloud and camera poses: Go to `File > Import model` and select `[workspace_folder]/sparse/0/`
- For dense point cloud: Go to `File > Import from` and select `[workspace_folder]/dense/0/fused.ply`
- For mesh: Go to `File > Import from` and select `[workspace_folder]/dense/0/meshed-poisson.ply`

## Running custom pipeline
1. Open your terminal and navigate to the project folder. Activate a virtual environment as most PyTorch projects work well in that.
2. Run `colmap image_undistorter --image_path "PATH_TO_south-building/images/" --input_path "[workspace_folder]/sparse/0/" --output_path "CUSTOM_OUTPUT_FOLDER" --output_type COLMAP --max_image_size 2000`
3. Run `py bounded_plane_sweep.py --images "[CUSTOM_OUTPUT_FOLDER]/images/" --sparse "[CUSTOM_OUTPUT_FOLDER]/sparse/" --output "CUSTOM_RESULTS_FOLDER" --save-intermediate`
4. Run `py evaluate_and_mesh.py --custom-ply "[CUSTOM_RESULTS_FOLDER]/custom_dense.ply" --colmap-ply "[workspace_folder]/dense/0/fused.ply" --output-dir "CUSTOM_EVALUATION_FOLDER" --mesh`

**Note:** You need to replace the path in `[]` with actual paths.

## Final and main results
The `CUSTOM_RESULTS_FOLDER` will contain `custom_dense.ply`, the dense point cloud and `reconstruction_report.json`. \
The `CUSTOM_EVALUATION_FOLDER` will contain `custom_plane_sweep_poisson_mesh.ply` as the mesh and rest of the results and metrics which are [here](https://github.com/tg24162/Computer-Vision-Project/tree/main/results/mesh_and_metrics).

This dense point cloud and the mesh can be imported in a similar manner as above to view the output.

## Results
