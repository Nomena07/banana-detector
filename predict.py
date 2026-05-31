import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
from PIL import Image
import sys
import os

class BananaDetector:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.classes = ['green_unripe', 'not_banana', 'overripe', 'red_unripe', 'yellow_ripe']
        
        self.labels = {
            'green_unripe': 'Non mûre (Verte)',
            'red_unripe': 'Non mûre (Rouge)',
            'yellow_ripe': 'Mûre (Jaune)',
            'overripe': 'Trop mûre',
            'not_banana': 'Pas une banane'
        }
        
        # Charger le modèle
        self.model = models.resnet50()
        self.model.fc = nn.Linear(self.model.fc.in_features, 5)
        
        if os.path.exists('banana_model.pth'):
            self.model.load_state_dict(torch.load('banana_model.pth', map_location=self.device))
            print("✅ Modèle chargé")
        else:
            print("⚠️ Aucun modèle entraîné trouvé")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def predict(self, image_path):
        if isinstance(image_path, str):
            img = cv2.imread(image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image_path
        
        pil_img = Image.fromarray(img)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            pred_idx = torch.argmax(probs).item()
        
        return {
            'classe': self.classes[pred_idx],
            'etat': self.labels[self.classes[pred_idx]],
            'confiance': probs[pred_idx].item()
        }

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Exemple: python predict.py banane.jpg")
        return
    
    detector = BananaDetector()
    result = detector.predict(sys.argv[1])
    
    print(f"\n🍌 Résultat: {result['etat']}")
    print(f"📊 Confiance: {result['confiance']:.1%}")

if __name__ == '__main__':
    main()
