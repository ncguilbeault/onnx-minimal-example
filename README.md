# ONNX Minimal Example

This repo shows a minimal example for how to run an ONNX model (with CUDA support) in C# using Wine, starting from creating the model in Python using PyTorch, exporting the model into the ONNX format, and then creating a dotnet-8 / .NET framework executable which can be run with Wine that loads the model and performs inference.

## Build

First, place a video into the `data/` folder. Then, you should run:

```bash
uv run main.py
```

This will load the data, create a simple convolutional neural network, and then export the model into the ONNX format inside of the `models/` folder.

Next, you have to build the executable programs with dotnet using:

```bash
dotnet build --self-contained
```

Ensure wine is installed and a wine prefix created. Ensure you have the [nvidia-libs](https://github.com/SveSop/nvidia-libs) installed into the wine prefix. You will also need to download the `.zip` Windows libraries from the [nvidia archive]():

- cuda_cudart
- cudnn
- libcublas
- libcufft

Unzip the libraries and copy or symlink all of the extracted binary `.dll` files into the build output folder. For example, this was used for the `cuda_cudart` library:

```bash
unzip cuda_cudart-windows-x86_64-12.9.79-archive.zip
cp cuda_cudart-windows-x86_64-12.9.79-archive/bin/* bin/Debug/net472/winx64/
```

Do this for all downloaded zip folders.

Finally, run the built executable in wine.