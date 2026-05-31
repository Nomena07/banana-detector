import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
import numpy as np
import os

class BananaDetector:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.classes = ['green_unripe', 'not_banana', 'overripe', 'red_unripe', 'yellow_ripe']
        
        self.labels = {
            'green_unripe': 'Non mure (Verte)',
            'red_unripe': 'Non mure (Rouge)',
            'yellow_ripe': 'Mure (Jaune)',
            'overripe': 'Trop mure',
            'not_banana': 'Pas une banane'
        }
        
        self.model = models.resnet50()
        self.model.fc = nn.Linear(self.model.fc.in_features, 5)
        
        if os.path.exists('banana_model.pth'):
            self.model.load_state_dict(torch.load('banana_model.pth', map_location=self.device))
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def predict(self, frame):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            pred_idx = torch.argmax(probs).item()
        
        return self.labels[self.classes[pred_idx]], probs[pred_idx].item()

from PIL import Image

def main():
    detector = BananaDetector()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Webcam non trouvée")
        return
    
    print("🎥 Webcam démarrée - Appuyez sur 'q' pour quitter")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        label, confidence = detector.predict(frame)
        text = f"{label} ({confidence:.1%})"
        
        # Affichage
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, (0, 255, 0), 2)
        
        cv2.imshow('Banana Detector', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
