import torch.nn as nn
import torchvision.models as models
import torch

class ResNetUnRelative(nn.Module):

    def __init__(self, base_model, pretrained, K=1000):
        super().__init__()
        model_function = self.get_resnet(base_model)
        model = model_function(pretrained=pretrained, norm_layer=nn.BatchNorm2d)
        # model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # MPIIGaze输入图像为单通道
        self.features = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
        )
        self.gaze_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
        )
        # use logvar instead of var !!!
        self.logvar_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1, bias=False),
        )
        self.final_layer = nn.Linear(256, 2)
        self._initialize_weight()

    def _initialize_weight(self) -> None:
        nn.init.xavier_normal_(self.final_layer.weight)
        nn.init.zeros_(self.final_layer.bias)
        if type(self.gaze_head) == nn.Linear:
            nn.init.xavier_normal_(self.mu_head.weight)
            nn.init.zeros_(self.mu_head.bias)
        if type(self.logvar_head) == nn.Linear:
            nn.init.kaiming_normal_(self.logvar_head.weight)
            nn.init.zeros_(self.logvar_head.bias)

    def get_resnet(self, resnet_name):
        if "resnet18" == resnet_name:
            return models.resnet18
        elif "resnet34" == resnet_name:
            return models.resnet34
        elif "resnet50" == resnet_name:
            return models.resnet50
        elif "resnet101" == resnet_name:
            return models.resnet101
        elif "resnet152" == resnet_name:
            return models.resnet152
        else:
            raise NotImplementedError

    def forward(self, x):
        z = self.features(x)   # tensor:
        z = z.flatten(start_dim=1)
        g_feature = self.gaze_head(z)
        gaze = self.final_layer(g_feature)
        logvar = self.logvar_head(z)
        logvar = torch.sigmoid(logvar)
        g_feature = nn.functional.normalize(g_feature, dim=1)

        return gaze
