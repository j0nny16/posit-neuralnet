# PositNN

Framework in C++ for Deep Learning (training and testing) using <a href="https://posithub.org/" target="_blank">Posits</a>.
The posits are emulated with <a href="https://github.com/stillwater-sc/universal" target="_blank">stillwater-sc/universal</a> library and the deep learning is based in <a href="https://pytorch.org/" target="_blank">PyTorch</a>.

This is being developed for a thesis to obtain a Master of Science Degree in Aerospace Engineering.

This is a fork of <a href="https://github.com/hpc-ulisboa/posit-neuralnet" target="_blank">hpc-ulisboa/posit-neuralnet</a> that computes the same results much faster, with more layers and fixes:

| Branch or tag | What it is |
|---|---|
| branch `main` | the current version: all fixes, all layers, fast |
| branch `thesis` | fast as well, but with the results of the version that a bachelor's thesis used in July 2026, including its errors |
| tag `thesis-submission` | that version itself |
| tag `thesis-gan` | the first layers for GANs, shortly after |
| tag `reference-original` | the layers of `main` before the acceleration, to compare with |

---

## Table of Contents

- [Examples](#examples)
- [Installation](#installation)
- [Features](#features)
- [Usage](#usage)
- [Tests](#tests)
- [Cite](#cite)
- [Contributing](#contributing)
- [Team](#team)
- [Support](#support)
- [License](#license)

---

## Examples

Folder "examples" includes: example of CMakeLists.txt for a project, an example of a FC Neural Network applied to the MNIST dataset, and LeNet-5 applied to the MNIST dataset. To know how to run an example, check the section [Tests](#tests).

- Example of training LeNet-5 on Fashion MNIST using posits
![training lenet-5 on mnist using posits](examples/FashionMNIST_LeNet5.png?raw=true "Example of training LeNet-5 on MNIST using posits")

---

## Installation

### Requirements

- <a href="https://github.com/j0nny16/fastposit" target="_blank">fastposit</a>, the accelerated posits of <a href="https://github.com/stillwater-sc/universal" target="_blank">stillwater-sc/universal</a>. It adds the header `universal/number/posit/batch.hpp`, the operations on arrays of posits, which PositNN uses
- <a href="https://pytorch.org/get-started/locally/" target="_blank">PyTorch for C++ (LibTorch)</a>
- cmake >= v3.12
- gcc >= v10 or clang >= v12, for C++20
- glibc >= v2.17

### Setup

- Clone this repository
```shell
$ git clone https://github.com/j0nny16/posit-neuralnet.git
$ git clone https://github.com/j0nny16/fastposit.git posit-neuralnet/include/universal
```

- The posit library is expected in `include/universal`. If it is elsewhere, name its folder when you configure a project
```shell
$ cmake .. -DUNIVERSAL_DIR="/path/to/universal"
```

- Download appropriate PyTorch for C++ (LibTorch) and unzip also inside include folder

<a href="https://pytorch.org/get-started/locally/" target="_blank">https://pytorch.org/get-started/locally/</a>



---

## Features
- Use any posit configuration
- Activation functions: ReLU, LeakyReLU, Sigmoid, Tanh
- Layers: Batch Normalization (1d and 2d), Convolution, Transposed Convolution, Dropout, Linear (Fully-Connected), Pooling (average and max)
- Loss functions: Cross-Entropy, Binary Cross-Entropy (also with logits), Mean Squared Error
- Optimizers: SGD, Adam, with optional loss scaling
- Optional: one scale for every tensor of weights, activations and gradients, see below
- Tensor class: StdTensor
- Parallelization: multithreading with std::thread
- Fast by default, with the results of the loops with quires, bit for bit:
  - vector code for posits of 8, 16 and 32 bits on processors with AVX2, and scalar code for other processors and other posits of up to 32 bits. The program chooses when it runs
  - the CMakeLists.txt of the examples build for the processor at hand (`-DNATIVE=OFF` for a program that other computers can run) with one thread for every core (`-DLL_THREADS=4` for another number)
  - `POSITNN_VECTORIZED=0` turns the fast code off
  - `POSITNN_CONV2D_GRADIENT_SUM` leaves the gradients of `Conv2d`, `TransposedConv2d` and `BatchNorm2d` as sums over the batch. All layers take the mean otherwise
  - `set_parallel_threads(n)` changes the number of threads while a program runs, up to `LL_THREADS`
  - `vectorized::accelerator<nbits, es>` hands the products and convolutions of a type to other code, for example for a graphics card

### One scale for every tensor

Posits are most precise near 1, and those of 8 bits or less have little range. `scale_tensors()` gives every tensor of weights, activations and
gradients a power of two of its own that brings its numbers there. It is off by default, and then every result is the same as without this feature.

```cpp
net.scale_tensors();                                          // before training, and again after setting weights by hand
StdTensor<O> const output = scale::plain<O>(net.forward(x));  // without a scale, in a wider posit
cross_entropy_loss<O, O> loss(output, target);
loss.backward_scaled<B>(net);                                 // B: the type of the backward pass
```

A tensor stands for its elements times 2<sup>`exponent()`</sup>. `Linear`, `Conv2d` and `TransposedConv2d` add up their products exactly, round them to a posit
of 16 bits (32 for types with more than 8), take the scale from these, and round to the type of the network. `ReLU`, `LeakyReLU`, `Dropout` and the pooling layers keep the exponent,
`Sigmoid` and `Tanh` remove it. Batch normalization, `LogSoftmax` and the losses do not know scales and throw if they get one. See [scale.hpp](include/positnn/tensor/scale.hpp).

### Dynamic loss scaling

`CenteredLossScaler` multiplies the loss by a power of two that follows the gradients during training. The usual rule for floats waits for infinity or NaN, which posits never reach:
they stay at their largest number. This one counts in every tenth step how large the gradients are. It takes the scale that brings most of them to where posits are precise, among
those that leave less than 0.1 % at the largest number.

```cpp
CenteredLossScaler<B> scaler;         // B: the type of the backward pass
scaler.backward(loss, net);           // instead of loss.backward(net)
optimizer.step(scaler.scale());       // divides the gradients by the scale again
scaler.update();
```

For a rule of your own, derive from `LossScaler` and write `next()`, which gets the counts and returns the exponent of the new scale. See [LossScaler.hpp](include/positnn/optimizer/LossScaler.hpp).

### Emulated formats: MX, NVFP4 and posits with block scales

`#include <positnn/rounded/layers.hpp>` after `<positnn/positnn>` adds versions of `Linear`, `Conv2d`, `TransposedConv2d`, `MaxPool2d`, `Dropout`, `Sigmoid` and
`Adam` for `float`. They compute in `float32` and round the operands of products and convolutions to other formats: those of OCP MX, NVFP4, and
posits of up to 16 bits, also with a bounded regime (b-posits), with or without scales, and any format of your own (`rounded::add_format`). A network that is a template over its types takes them without changes. What is rounded
is set before the network is made:

```cpp
auto scheme = std::make_shared<rounded::Scheme>();
scheme->weight = rounded::parse_format("nvfp4");
scheme->activation = rounded::parse_format("mxfp8");
scheme->gradient = rounded::parse_format("posit8_1t");
rounded::current_scheme() = scheme;
Linear<float> layer(784, 128);
```

The names of the formats are in [formats.hpp](include/positnn/rounded/formats.hpp), the directions of the blocks in
[layers.hpp](include/positnn/rounded/layers.hpp). This shows what a format does to the training, not how fast it is. The layers for posits are not affected.

---

## Usage
- Copy the CMakeLists.txt inside examples and adapt to your setup, namely, the directories of universal and PositNN
- Build your project
```shell
$ mkdir build; cd build
$ cmake .. -DCMAKE_PREFIX_PATH="/path/to/libtorch"
$ make
```
## Tests

To check if everything is installed correctly, you can try one of the examples. The following steps describe how to test the mnist_fcnn example.

- Go to the project folder
```shell
$ cd examples/mnist_fcnn
```
- (Optional) Edit CMakeLists.txt to your configuration. Configure positnn and universal path. The one given assumes that they are both inside the include folder at the repository root directory, that is, from your current path:
```shell
../../include
../../include/universal/include/sw
```
- Build the project. Specify absolute path to PyTorch (LibTorch) folder. This example assumes that the folder is also inside the include folder.
```shell
$ mkdir build; cd build
$ cmake .. -DCMAKE_PREFIX_PATH="/home/gonced8/posit-neuralnet/include/libtorch"
$ make
```

- Run program. If you're saving the models, make sure the appropriate output folder exists.
```shell
$ ./train_posit
```

---

## Cite
```bibtex
@InProceedings{Raposo2021,
  author      = {Gonçalo Raposo and Pedro Tom{\'{a}}s and Nuno Roma},
  booktitle   = {{ICASSP} 2021 - 2021 {IEEE} International Conference on Acoustics, Speech and Signal Processing ({ICASSP})},
  title       = {{PositNN: Training Deep Neural Networks with Mixed Low-Precision Posit}},
  year        = {2021},
  month       = {jun},
  pages       = {7908–7912},
  publisher   = {{IEEE}},
  abstract    = {Low-precision formats have proven to be an efficient way to reduce not only the memory footprint but also the hardware resources and power consumption of deep learning computations. Under this premise, the posit numerical format appears to be a highly viable substitute for the IEEE floating-point, but its application to neural networks training still requires further research. Some preliminary results have shown that 8-bit (and even smaller) posits may be used for inference and 16-bit for training, while maintaining the model accuracy. The presented research aims to evaluate the feasibility to train deep convolutional neural networks using posits. For such purpose, a software framework was developed to use simulated posits and quires in end-to-end training and inference. This implementation allows using any bit size, configuration, and even mixed precision, suitable for different precision requirements in various stages. The obtained results suggest that 8-bit posits can substitute 32-bit floats during training with no negative impact on the resulting loss and accuracy.},
  doi         = {10.1109/ICASSP39728.2021.9413919},
  eprint      = {2105.00053},
  eprintclass = {cs.LG},
  eprinttype  = {arXiv},
  keywords    = {posit numerical format, low-precision arithmetic, deep neural networks, training, inference},
  url         = {https://ieeexplore.ieee.org/document/9413919},
}
```

## Contributing

If you'd like to get involved, e-mail me at gonced8@gmail.com

---

## Team
### Student
- Gonçalo Eduardo Cascalho Raposo - <a href="https://github.com/gonced8" target="_blank">@gonced8</a>

### Supervisors
- Prof. Nuno Roma
- Prof. Pedro Tomás - <a href="https://github.com/pedrotomas" target="_blank">@pedrotomas</a>
---

## Support

Reach out to me at: gonced8@gmail.com

---

## License

[![License](http://img.shields.io/:license-mit-blue.svg?style=flat-square)](http://badges.mit-license.org)

- **[MIT license](http://opensource.org/licenses/mit-license.php)**
- README.md based from <a href="https://gist.github.com/fvcproductions/1bfc2d4aecb01a834b46" target="_blank">FVCproductions</a>.
