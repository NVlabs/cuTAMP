# cuTAMP: Differentiable GPU-Parallelized Task and Motion Planning

### [🌐 Project Website](https://cutamp.github.io) | [📝 Paper](https://arxiv.org/abs/2411.11833)

> **Differentiable GPU-Parallelized Task and Motion Planning**  
> [William Shen](https://shen.nz/)<sup>1,2</sup>,
> [Caelan Garrett](http://web.mit.edu/caelan/)<sup>2</sup>,
> [Nishanth Kumar](https://nishanthjkumar.com/)<sup>1,2</sup>,
> [Ankit Goyal](https://imankgoyal.github.io/)<sup>2</sup>,
> [Tucker Hermans](https://profiles.faculty.utah.edu/u6002596)<sup>2,3</sup>,  
> [Leslie Pack Kaelbling](https://people.csail.mit.edu/lpk/)<sup>1</sup>,
> [Tomás Lozano-Pérez](https://people.csail.mit.edu/tlp/)<sup>1</sup>,
> [Fabio Ramos](https://fabioramos.github.io/Home.html)<sup>2,4</sup>  
> <sup>1</sup>[MIT CSAIL](https://www.csail.mit.edu/),
> <sup>2</sup>[NVIDIA Research](https://www.nvidia.com/en-us/research/),
> <sup>3</sup>[University of Utah](https://www.utah.edu/),
> <sup>4</sup>[University of Sydney](https://www.sydney.edu.au/)  
> _Robotics: Science and Systems (**RSS**), 2025_

**Table of Contents:**

- [Installation](#installation)
- [Getting Started](#getting-started)
- [Examples](#examples)
    - [Tetris Packing](#tetris-packing)
    - [Optimizing Soft Costs](#optimizing-soft-costs)
    - [Searching over Plan Skeletons](#searching-over-plan-skeletons)
- [Troubleshooting](#troubleshooting)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Installation

**Pre-Requisites:**

- cuTAMP depends on [cuRobo](https://curobo.org/), which has specific
  [hardware requirements](https://curobo.org/get_started/1_install_instructions.html#system-requirements)
- **GPU**: NVIDIA GPU with Volta or newer architecture
- **Python**: 3.10+ (we've only tested with Python 3.10)
- **PyTorch**: 2.0+ is recommended

### 1. Setup the Python environment

```bash
# We use conda, but feel free to use your favorite Python environment manager
conda create --name cutamp python=3.10 -y
conda activate cutamp
```

### 2. Install PyTorch

You **must** install a PyTorch version that is built for a CUDA version less than or equal to your CUDA Toolkit version.
This ensures that cuRobo compiles in the next step. To check your CUDA Toolkit version, run:

```bash
# Look for something like "release 12.6"
nvcc --version
```

If you don't have the CUDA Toolkit installed, install it via the official NVIDIA installer:
https://developer.nvidia.com/cuda-downloads

> ✅ Pick a version that's supported by your GPU drivers.  
> ⚠️ Don't overwrite your drivers unless you're sure, as it could cause issues with your system.

Then, install PyTorch using the command provided on the [PyTorch website](https://pytorch.org/get-started/locally/).
You can also install an [older version](https://pytorch.org/get-started/previous-versions/) of PyTorch if it better
matches your CUDA version:

```bash
# Example for latest PyTorch with CUDA 12.6
pip install torch torchvision torchaudio
```

### 3. Install cutamp

```bash
git clone https://github.com/NVlabs/cuTAMP.git
cd cuTAMP
pip install -e .
```

### 4. Install cuRobo

> ⚠️ **Pin cuRobo to `v0.7.8`.** cuRobo `v0.8.0` introduced many breaking changes that
> are incompatible with cuTAMP, so do **not** use `v0.8.0` or `main`. Also do **not** use
> `v0.7.7` or earlier: those releases have a bug in the self-collision cost's
> `return_loss` backward pass that crashes cuTAMP's optimizer (it broadcasts the gradient
> incorrectly for cuTAMP's `[batch, timestep, n_spheres, 4]` sphere tensors). This was
> fixed upstream in `v0.7.8`, which is the last release before the `v0.8.0` breakage —
> hence the pin.

Before cloning cuRobo, make sure `git-lfs` is installed (used for pulling large assets).

```bash
sudo apt install git-lfs
git lfs install
```

Then clone cuRobo, check out the pinned `v0.7.8` tag, and install:

```bash
git clone https://github.com/NVlabs/curobo.git
cd curobo
git checkout v0.7.8

# This can take up to 20 minutes to install
pip install -e . --no-build-isolation

# Optional: Verify that all unit tests pass
pip install pytest
python -m pytest .
cd ..
```

> ⚠️ **Pin `warp-lang` to `< 1.13`.** cuRobo `v0.7.x` calls
> `wp.torch.device_from_torch`. `warp-lang 1.13` removed the public `warp.torch`
> namespace (1.11 and 1.12 still ship it but emit a deprecation warning), so cuRobo
> raises `AttributeError: module 'warp' has no attribute 'torch'` at runtime. cuTAMP's
> `pyproject.toml` already declares `warp-lang<1.13`, so a regular `pip install -e .` of
> cuTAMP will resolve to a compatible version (currently `1.12.x`). You only need the
> command below if you somehow ended up on `1.13+`:
>
> ```bash
> pip install "warp-lang<1.13"
> ```

For full cuRobo installation instructions, see: https://curobo.org/get_started/1_install_instructions.html

## Getting Started

Once installed, you can run the default demo using:

```bash
cutamp-demo
```

This runs the [cutamp/scripts/run_cutamp.py](cutamp/scripts/run_cutamp.py) script with the default parameters on the
Tetris environment with 3 blocks. We use [Rerun](https://rerun.io/) to visualize the optimization and plan.

- If you're on a machine with a display, you're now good to go!
- If you're on a **remote or headless machine** (i.e., no display), see the instructions below on how to run with or
  without the visualizer.

Toggle between different [timelines](https://rerun.io/docs/reference/viewer/timeline) in the Rerun visualizer to see
different aspects of the optimization and planning. For a general guide on how to use Rerun, see
[this guide](https://rerun.io/docs/getting-started/navigating-the-viewer)

### Remote Visualization with Rerun

If you're running cuTAMP on a remote server without a display, you have two options:

1. Forward the Rerun visualizer port to your local machine via SSH (see below), or
2. Disable the visualizer using the `--disable_visualizer` flag:
    ```bash
    cutamp-demo --disable_visualizer
    ```

**Reverse Tunnel Setup**

1. On your **local machine** (e.g., laptop), install Rerun and start the viewer:
    ```bash
    pip install rerun-sdk
    rerun
    ```
   Note the TCP port shown in the top right of the viewer (usually `9876`).
   > 💡 Try to match the `rerun-sdk` version on your local and remote machines to avoid compatibility issues.  
   > You can check the version on the remote machine with: `pip show rerun-sdk`
2. Create a reverse SSH tunnel from your local machine to the remote server:
    ```bash
    ssh -R 9876:127.0.0.1:9876 username@server
    ```
3. On the **remote machine**, run the demo:
    ```bash
    cutamp-demo
    ```
   The visualizer will connect and stream to your local Rerun viewer through the tunnel!

## Examples

The `cutamp-demo` command runs the [`cutamp/scripts/run_cutamp.py`](cutamp/scripts/run_cutamp.py) script with a number
of useful options.

> ⚠️ This script exposes only a subset of the functionality of cuTAMP. For more advanced usage, please refer to the
> source code directly.

To view the available options, run:

```bash
cutamp-demo -h
```

### Tetris Packing

The Tetris domain has 1, 2, 3, and 5 block variants named `tetris_{1,2,3,5}`. The `tetris_5` variant is the most
challenging and benefits from cost tuning and increasing the number of particles.

```bash
# Tetris packing with 3 blocks and motion planning after cuTAMP solve
# All plan skeletons are downward refinable, so 1 initial plan is sufficient
cutamp-demo --env tetris_3 --num_initial_plans 1 --motion_plan

# Tetris packing with 5 blocks and more particles and optimization steps
cutamp-demo --env tetris_5 --num_particles 2048 --num_opt_steps 2000 \
  --num_initial_plans 1 --motion_plan

# Tetris packing with 5 blocks and tuned cost weights
# You can try the --tuned_tetris_weights flag on other problems too (it works)!
cutamp-demo --env tetris_5 --num_particles 2048 --num_opt_steps 2000 \
  --num_initial_plans 1 --motion_plan --tuned_tetris_weights
```

<img src="docs/tetris_5_opt.gif" width="500" alt="Tetris 5 Block Optimization">

### Optimizing Soft Costs

```bash
# Minimize the distance between the objects for 10 seconds
cutamp-demo --env blocks --optimize_soft_cost --soft_cost min_obj_dist --max_duration 10

# Maximize the distance between the objects for 10 seconds
cutamp-demo --env blocks --optimize_soft_cost --soft_cost max_obj_dist --max_duration 10
```

<img src="docs/min_obj_dist.gif" width="500" alt="Minimize Object Distance Optimization">

### Searching over Plan Skeletons

In the Stick Button domain, enabling subgraph caching speeds up particle initialization across plan skeletons.

```bash
# Stick button domain with Franka Panda
cutamp-demo --env stick_button --robot panda --num_initial_plans 100 --cache_subgraphs

# Stick button domain with UR5. The UR5 doesn't need to use the stick.
# Cross-embodiment generalization!
cutamp-demo --env stick_button --robot ur5 --num_initial_plans 100 --cache_subgraphs
```

<img src="docs/stick_button.png" width="500" alt="Stick Button Domain">

### Helpful Flags

- `--disable_visualizer`: disable the rerun visualizer. This is useful for benchmarking or headless runs.
- `--viz_interval`: control how often the visualizer updates (default is 10). Increase to reduce visualization overhead
  and network bandwidth usage.
- `--disable_robot_mesh`: skip robot mesh rendering (saves bandwidth and load time when visualizing remotely).

## Troubleshooting

If you encounter any issues not covered below,
please [open an issue](https://github.com/williamshen-nz/cutamp-clean/issues/new).
Make sure to describe your setup and detail the problem you're facing.

### Running out of GPU Memory

```text
torch.OutOfMemoryError: CUDA out of memory...
```

Try reducing the number of particles (the default is 1024):

```bash
cutamp-demo --num_particles 256
```

### Rerun installation fails

On some systems, especially older Linux distros, the `rerun-sdk` wheel may not be availabe on PyPI.

**Solution**: try installing via `conda` via the `conda-forge` channel. See the instructions here: https://rerun.io/docs/getting-started/installing-viewer#python

### Numpy version mismatch

If you see an error like:

```text
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.2.6...
```

This is due to a known compatibility issue between newer numpy versions and extensions built against older numpy ABI.

**Fix**: Downgrade numpy to a 1.x version:

```bash
pip install "numpy<2"
```

### `ImportError ... GLIBCXX ... not found`

You can try installing `GLIBCXX` via conda:

```bash
conda install -c conda-forge libstdcxx-ng -y
```

### cuRobo errors / crashes (`module 'warp' has no attribute 'torch'`, self-collision backward)

cuTAMP pins cuRobo to `v0.7.8` for a reason — see [Install cuRobo](#4-install-curobo).
If you are seeing either of the following, you are likely on the wrong cuRobo version
and/or a too-new `warp-lang`:

```text
AttributeError: module 'warp' has no attribute 'torch'
```

**Fix**: pin `warp-lang` to `< 1.13`:

```bash
pip install "warp-lang<1.13"
```

(cuTAMP's `pyproject.toml` already declares this upper bound, so this only comes up if
cuRobo's unbounded `warp-lang>=0.9.0` resolved past it before cuTAMP was installed, or
if something else forced `warp-lang 1.13+`.)

```text
RuntimeError: The size of tensor a (4) must match the size of tensor b (...) at non-singleton dimension 3
```

This comes from cuRobo's `SelfCollisionDistance` backward (`return_loss=True` path) and
is present in `v0.7.7` and earlier. It was fixed upstream in `v0.7.8`, so installing the
pinned `v0.7.8` tag resolves it.

### cuTAMP can't find any satisfying particles for my new domain

If you've created a new placement surface, make sure you set the tolerance appropriately here for the surface name: 
[cutamp/scripts/utils.py](cutamp/scripts/utils.py#L19).

Additionally, check the logs and analyze which constraints have been violated. Try loosening the threshold for those
constraints to debug.

## Acknowledgements

We thank [Balakumar Sundaralingam](https://balakumar-s.github.io/) for his extensive support with using and debugging
[cuRobo](https://github.com/NVlabs/curobo).

## Citation

If you use cuTAMP in your research, please consider citing our paper:

```bibtex
@inproceedings{shen2025cutamp,
    title={Differentiable GPU-Parallelized Task and Motion Planning},
    author={Shen, William and Garrett, Caelan and Kumar, Nishanth and Goyal, Ankit and Hermans, Tucker and Kaelbling, Leslie Pack and Lozano-P{\'e}rez, Tom{\'a}s and Ramos, Fabio},
    booktitle={Robotics: Science and Systems},
    year={2025}
}
```
