# Inverse Kinematics with Skinning

Skeletal animation of a skinned mesh: the skeleton is posed with forward or inverse kinematics, and the mesh follows it.

* **Skinning** - linear blend skinning. Each vertex is a weighted sum of its rest position transformed by the joints that influence it.
* **Forward Kinematics (FK)** - computes every joint's global transform from its parent, its Euler angles and its joint orientation.
* **Inverse Kinematics (IK)** - moves the joints so the IK handles reach their target positions. The Jacobian of the FK function is computed with automatic differentiation (ADOL-C), and the angle update is a damped least squares (Tikhonov-regularised) solve using Eigen.

## Results

![Skinned Armadillo with the skeleton and joint handles overlaid, demo 1](/result/pt1.gif)

![Skinned Armadillo with the skeleton and joint handles overlaid, demo 2](/result/pt2.gif)

## Running

* **Windows:** open `VS2017/IK.sln` and build. The model folders bundle the DLLs they need.
* **macOS / Linux:** install ADOL-C and point `ADOLC_ROOT` in the `Makefile` at it, then run `make` followed by `./run.sh`.

`run.sh` loads the Armadillo model. A `dragon/` model is included too; edit `run.sh` to use it.

## Credits

Starter code by Jernej Barbic and Yijing Li. The `vega/` support library is &copy; Carnegie Mellon University under a BSD-style license (see the file headers). [Eigen](https://eigen.tuxfamily.org) and [ADOL-C](https://github.com/coin-or/ADOL-C) are bundled under their own licenses.
