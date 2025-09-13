import torch
import torch.nn as nn
import timm


class NeuralNet(nn.Module):
    def __init__(self, num_metadata_features=0, use_metadata=True):
        super().__init__()
        self.use_metadata = use_metadata

        # Backbone с явным указанием global pooling
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            num_classes=0,
            in_chans=3,
            global_pool="avg",  # Важно!
        )
        backbone_features = self.backbone.num_features

        # Оптимизированный регрессор
        if use_metadata:
            input_features = backbone_features + num_metadata_features
            self.regressor = nn.Sequential(
                nn.Linear(input_features, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )
        else:
            self.regressor = nn.Sequential(
                nn.Linear(backbone_features, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )

    def forward(self, x, metadata=None):
        image_features = self.backbone(x)

        if self.use_metadata and metadata is not None:
            # Проверка совпадения размеров батча
            if image_features.size(0) != metadata.size(0):
                raise ValueError("Batch size mismatch between images and metadata")
            combined = torch.cat([image_features, metadata], dim=1)
            return self.regressor(combined)
        else:
            return self.regressor(image_features)
