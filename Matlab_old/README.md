## Disclaimer

I started this project in MATLAB using the files in this folder. After determining that the direct graph-of-function constraint

```math
\begin{bmatrix} \dot{\xi} & \dot{\eta} & \ddot{\xi} & \ddot{\eta} \end{bmatrix}^T
\in
\begin{bmatrix} \mathbf{I}_4 & \mathbf{0}_{4\times 1} \end{bmatrix}
\left( \Phi \cap_{\left[\begin{smallmatrix} \mathbf{0}_{1\times 4} & 1 \end{smallmatrix}\right]} [-\varphi_{max},\, \varphi_{max}] \right)
```

added too much complexity for practical use, I transitioned to Python, creating the Python files in this repo.
As such, the MATLAB files in this directory are incomplete and do not reproduce the results shown in my write-up. They are included solely to be comprehensive in my documentation of the project.
