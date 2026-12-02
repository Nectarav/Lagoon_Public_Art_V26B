import os
import torch
import torch.nn as nn
import torchvision.models as models
import joblib
from PIL import Image
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import pandas as pd

# model directories
models_folder = "C:/Users/Owner/Documents/Lagoon_Public_Art_V26B/Code/models"
model_path_resnet152 = os.path.join(models_folder, "condition_assessment_model_resnet152.pkl")

# data directory
test_data_folder = "C:/Users/Owner/Documents/Lagoon_Public_Art_V26B/Photos/Presentation_Artifacts"

old_data_folder = "C:/Users/Owner/Documents/Lagoon_Public_Art_V26B/Old_Datasets/photos"

transform = transforms.Compose([
	transforms.Resize((400,400)),
	transforms.ToTensor()
])

class MultiHeadResNet(nn.Module):
    def __init__(self, class_counts, pretrained=False):
        super().__init__()
        weights = models.ResNet152_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet152(weights=weights)
        feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(feat, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n))
            for n in class_counts
        ])

    def forward(self, x):
        f = self.backbone(x)
        return [head(f) for head in self.heads]


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# load model
model_data = joblib.load(model_path_resnet152)
attributes = model_data['attributes']
class_names = model_data['class_names']

class_counts = [len(class_names[a]) for a in attributes]
model = MultiHeadResNet(class_counts, pretrained=False)
model.load_state_dict(model_data['model_state_dict'])
model = model.to(device)
model.eval()

def open_data(path):
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
    filenames = sorted(f for f in os.listdir(path) if f.lower().endswith(exts))
    img_tensors = []
    for f in tqdm(filenames):
        img = Image.open(os.path.join(path, f)).convert('RGB')
        img_tensors.append(transform(img))
    return filenames, img_tensors

filenames, test_data = open_data(old_data_folder)

def predict(model, img_tensors, batch_size=16):
    all_preds = []   # list of (batch, 7) index tensors
    all_conf = []    # list of (batch, 7) confidence tensors

    with torch.no_grad():
        for start in range(0, len(img_tensors), batch_size):
            batch = torch.stack(img_tensors[start:start + batch_size]).to(device)
            outputs = model(batch)   # list of 7 tensors, each (batch, n_classes)

            probs = [torch.softmax(o, dim=1) for o in outputs]
            conf, idx = zip(*[p.max(dim=1) for p in probs])

            all_preds.append(torch.stack(idx, dim=1).cpu())
            all_conf.append(torch.stack(conf, dim=1).cpu())

    return torch.cat(all_preds).numpy(), torch.cat(all_conf).numpy()

preds, confs = predict(model, test_data)

rows = []
for i, fname in enumerate(filenames):
    row = {'filename': fname}
    for j, attr in enumerate(attributes):
        row[attr] = class_names[attr][preds[i, j]]
        row[f'{attr}_confidence'] = round(float(confs[i, j]), 4)
    rows.append(row)

df = pd.DataFrame(rows)
out_path = os.path.join(models_folder, 'CSV_Results/old_data_predictions.csv')
df.to_csv(out_path, index=False)
df.head()