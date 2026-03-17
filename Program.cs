using OpenCV.Net;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Runtime.InteropServices;
using System.Drawing;

var modelPath = "models/model.onnx";
// var modelPath = "/home/nicholas/bonsai-sleap/models/centered_instance/model.onnx";

Console.WriteLine($"Using model: {modelPath}...");

using var sessionOptions = new SessionOptions();

Console.WriteLine($"Using session options: {sessionOptions}...");

using var cudaOptions = new OrtCUDAProviderOptions();

Console.WriteLine($"Configuring CUDA provider with options: {cudaOptions}...");

sessionOptions.AppendExecutionProvider_CUDA(cudaOptions);
sessionOptions.ProfileOutputPathPrefix = "logs/onnxruntime_profile";
sessionOptions.EnableProfiling = true;

using var session = new InferenceSession(modelPath, sessionOptions);

Console.WriteLine("Inference session started successfully!");

var availableProviders = OrtEnv.Instance().GetAvailableProviders();
Console.WriteLine($"Available execution providers: {string.Join(", ", availableProviders)}");

var inputMeta = session.InputMetadata;

Console.WriteLine("Input metadata:");
foreach (var input in inputMeta)
{    
    Console.WriteLine($"- Name: {input.Key}, Type: {input.Value.ElementType}, Shape: [{string.Join(", ", input.Value.Dimensions)}]");
}

var inputName = inputMeta.Keys.First();

var outputMeta = session.OutputMetadata;

foreach (var output in outputMeta)
{
    Console.WriteLine($"- Name: {output.Key}, Type: {output.Value.ElementType}, Shape: [{string.Join(", ", output.Value.Dimensions)}]");
}

var outputName = outputMeta.Keys.First();

Console.WriteLine($"Using input: {inputName} and output: {outputName} for inference.");

// var videoFile = "Z:\\home\\nicholas\\bonsai_onnx_minimal_example\\data\\video.mp4";
var videoFile = "/home/nicholas/bonsai_onnx_minimal_example/data/video.mp4";

Console.WriteLine($"Loading video file: {videoFile}...");

var directoryExists = Directory.Exists(Path.GetDirectoryName(videoFile));
var fileExists = File.Exists(videoFile);
Console.WriteLine($"Directory exists: {directoryExists}");
Console.WriteLine($"File exists: {fileExists}");

var capture = OpenCV.Net.Capture.CreateFileCapture(videoFile);
var initFrame = capture.QueryFrame();
var frame = new IplImage(new OpenCV.Net.Size(initFrame.Width, initFrame.Height), IplDepth.U8, 1);
CV.CvtColor(initFrame, frame, ColorConversion.Bgr2Gray);

Console.WriteLine($"Video loaded successfully. Image dimensions: {frame.Width},{frame.Height}");

ReadOnlySpan<int> inputSize = stackalloc int[] { 1, 1, frame.Height, frame.Width };
Memory<byte> totalSize = new byte[inputSize[0] * inputSize[1] * inputSize[2] * inputSize[3]];
var tensor = new DenseTensor<byte>(totalSize, inputSize);

Console.WriteLine($"Created tensor with shape: [{string.Join(", ", tensor.Dimensions.ToArray())}]");

if (!MemoryMarshal.TryGetArray<byte>(tensor.Buffer, out var segment))
{
    throw new InvalidOperationException("Unable to pin tensor buffer.");
}

Console.WriteLine($"Pinned tensor buffer successfully. Buffer length: {segment.Count} bytes");

var handle = GCHandle.Alloc(segment.Array, GCHandleType.Pinned);
try
{
    var basePtr = IntPtr.Add(handle.AddrOfPinnedObject(), segment.Offset * sizeof(byte));
    using var data = new Mat(new OpenCV.Net.Size(frame.Width, frame.Height), Depth.U8, 1, basePtr);
    CV.Convert(frame, data);
}
finally
{
    handle.Free();
}

Console.WriteLine("Data copied to tensor successfully.");
Console.WriteLine($"Creating input for inference with name: {inputName}...");

var inputs = new List<NamedOnnxValue>
{
    NamedOnnxValue.CreateFromTensor(inputName, tensor)
};

Console.WriteLine("Running inference...");
using var results = session.Run(inputs);

Console.WriteLine($"Inference ran successfully with {results.Count()} output(s).");

foreach (var result in results)
{
    Console.WriteLine($"Output name: {result.Name}, Type: {result.Value.GetType()}");
    if (result.Value is Tensor<float> outputTensor)
    {
        Console.WriteLine($"Output tensor shape: [{string.Join(", ", outputTensor.Dimensions.ToArray())}]");
    }
    else
    {
        Console.WriteLine("Output is not a tensor of floats.");
    }
}