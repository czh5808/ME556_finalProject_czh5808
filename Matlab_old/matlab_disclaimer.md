## Disclaimer

I started this project in matlab using the files in this folder. After determining the direct graph of function constraint:

\begin{equation} \label{orig_GoF}
      \begin{bmatrix}
          \dot{\xi}&\dot{\eta}&\ddot{\xi}&\ddot{\eta}
      \end{bmatrix}^T \!\in\! \begin{bmatrix}
          \eye_4 & \zeros_{4\times 1}
      \end{bmatrix}\!\bigl( \Phi \cap_{\left[\begin{smallmatrix} \zeros_{1\times 4} & 1 \end{smallmatrix}\right]} \clint{-\varphi_{max}}{\varphi_{max}} \bigr)
\end{equation}

added too much complexity for practical use, I transition over to the python, creating the python files in this repo. 
As such, the matlab files in this directory are incomplete and do not reproduce the results shown in my write-up. They are included solely to be comprehensive in my documentation of the project.
