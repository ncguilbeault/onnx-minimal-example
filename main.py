import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchcodec.decoders import VideoDecoder
import os

class CustomModel(nn.Module):
    def __init__(self, video_size):
        super(CustomModel, self).__init__()
        self.channels = video_size[0]
        self.height = video_size[1]
        self.width = video_size[2] 
        self.conv1 = nn.Conv2d(self.channels, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(32 * (self.height // 4) * (self.width // 4), 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.float() / 255.0
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def main():
    decoder = VideoDecoder("./data/video.mp4")
    video_size = [1] + list(decoder[0].shape[1:])
    model = CustomModel(video_size)
    for frame in decoder:
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
        ])
        frame = transform(frame)
        output = model(frame.unsqueeze(0))
        break

    os.makedirs("models", exist_ok=True)

    torch.onnx.export(model, frame.unsqueeze(0), "models/model.onnx", input_names=["input"], output_names=["output"], dynamo=False)

if __name__ == "__main__":
    main()
