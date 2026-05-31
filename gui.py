import customtkinter as ctk
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
import os
import threading
import time
from datetime import datetime

# Configuration du thème moderne
ctk.set_appearance_mode("dark")  # Modes: "dark", "light", "system"
ctk.set_default_color_theme("blue")  # Thèmes: "blue", "green", "dark-blue"

class BananaDetectorGUI:
    def __init__(self):
        self.window = ctk.CTk()
        self.window.title("🍌 Banana Detector Pro")
        self.window.geometry("1200x700")
        self.window.minsize(1000, 600)
        
        # Variables
        self.model = None
        self.classes = ['green_unripe', 'not_banana', 'overripe', 'red_unripe', 'yellow_ripe']
        self.labels = {
            'green_unripe': '🍌 Non mûre (Verte)',
            'red_unripe': '🍌 Non mûre (Rouge)',
            'yellow_ripe': '✅ Mûre (Jaune)',
            'overripe': '⚠️ Trop mûre',
            'not_banana': '❌ Pas une banane'
        }
        self.colors = {
            'green_unripe': "#00FF00",
            'red_unripe': "#FF0000",
            'yellow_ripe': "#FFFF00",
            'overripe': "#800080",
            'not_banana': "#FFFFFF"
        }
        self.is_webcam_running = False
        self.cap = None
        self.current_image = None
        
        self.setup_ui()
        self.load_model()
        
    def setup_ui(self):
        """Configure l'interface utilisateur"""
        
        # Frame principale
        self.main_frame = ctk.CTkFrame(self.window)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Barre latérale gauche (contrôles)
        self.sidebar = ctk.CTkFrame(self.main_frame, width=280, corner_radius=10)
        self.sidebar.pack(side="left", fill="y", padx=(0, 10))
        self.sidebar.pack_propagate(False)
        
        # Titre dans la sidebar
        title_label = ctk.CTkLabel(
            self.sidebar, 
            text="🍌 Banana Detector", 
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label.pack(pady=20)
        
        # Sous-titre
        subtitle = ctk.CTkLabel(
            self.sidebar,
            text="Détection de maturité des bananes",
            font=ctk.CTkFont(size=12)
        )
        subtitle.pack(pady=(0, 30))
        
        # Section des actions
        actions_frame = ctk.CTkFrame(self.sidebar)
        actions_frame.pack(fill="x", padx=15, pady=10)
        
        ctk.CTkLabel(
            actions_frame, 
            text="Actions", 
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=(10, 10))
        
        # Boutons
        self.btn_image = ctk.CTkButton(
            actions_frame,
            text="📷 Charger une image",
            command=self.load_image,
            height=40,
            font=ctk.CTkFont(size=14)
        )
        self.btn_image.pack(pady=5, padx=10, fill="x")
        
        self.btn_webcam = ctk.CTkButton(
            actions_frame,
            text="🎥 Démarrer Webcam",
            command=self.toggle_webcam,
            height=40,
            font=ctk.CTkFont(size=14),
            fg_color="#2C7A47",
            hover_color="#1E5A35"
        )
        self.btn_webcam.pack(pady=5, padx=10, fill="x")
        
        self.btn_predict = ctk.CTkButton(
            actions_frame,
            text="🔍 Analyser",
            command=self.predict_current_image,
            height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#1E6BBC",
            hover_color="#155A9C"
        )
        self.btn_predict.pack(pady=5, padx=10, fill="x")
        
        self.btn_save = ctk.CTkButton(
            actions_frame,
            text="💾 Sauvegarder résultat",
            command=self.save_result,
            height=40,
            font=ctk.CTkFont(size=14),
            fg_color="#6C757D",
            hover_color="#5A6268"
        )
        self.btn_save.pack(pady=5, padx=10, fill="x")
        
        # État du modèle
        self.model_status = ctk.CTkLabel(
            self.sidebar,
            text="Modèle: ⚠️ Non chargé",
            font=ctk.CTkFont(size=12)
        )
        self.model_status.pack(pady=20)
        
        # Zone d'image principale
        self.image_frame = ctk.CTkFrame(self.main_frame)
        self.image_frame.pack(side="right", fill="both", expand=True)
        
        # Canvas pour l'image
        self.canvas = tk.Canvas(
            self.image_frame,
            bg="#2B2B2B",
            highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Zone de résultats à droite (dans l'image frame)
        self.results_frame = ctk.CTkFrame(self.image_frame, height=200, corner_radius=10)
        self.results_frame.pack(side="bottom", fill="x", padx=10, pady=10)
        
        # Résultat principal
        self.result_label = ctk.CTkLabel(
            self.results_frame,
            text="En attente d'analyse...",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#FFA500"
        )
        self.result_label.pack(pady=10)
        
        # Confiance
        self.confidence_label = ctk.CTkLabel(
            self.results_frame,
            text="Confiance: --%",
            font=ctk.CTkFont(size=14)
        )
        self.confidence_label.pack()
        
        # Barre de progression de confiance
        self.confidence_bar = ctk.CTkProgressBar(
            self.results_frame,
            width=400,
            height=15
        )
        self.confidence_bar.pack(pady=10)
        self.confidence_bar.set(0)
        
        # Détails des probabilités
        self.details_frame = ctk.CTkFrame(self.results_frame)
        self.details_frame.pack(fill="x", pady=10, padx=20)
        
        self.prob_bars = []
        for _ in range(5):
            frame = ctk.CTkFrame(self.details_frame)
            frame.pack(fill="x", pady=2)
            label = ctk.CTkLabel(frame, text="", width=200)
            label.pack(side="left", padx=5)
            bar = ctk.CTkProgressBar(frame, width=300, height=10)
            bar.pack(side="left", padx=5, fill="x", expand=True)
            value = ctk.CTkLabel(frame, text="0%", width=50)
            value.pack(side="right", padx=5)
            self.prob_bars.append((label, bar, value))
        
    def load_model(self):
        """Charge le modèle PyTorch"""
        model_path = 'banana_model.pth'
        
        if os.path.exists(model_path):
            try:
                self.model = models.resnet50()
                self.model.fc = nn.Linear(self.model.fc.in_features, 5)
                self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
                self.model.eval()
                self.model_status.configure(
                    text="✅ Modèle chargé avec succès",
                    text_color="#00FF00"
                )
            except Exception as e:
                self.model_status.configure(
                    text=f"❌ Erreur: {str(e)[:50]}",
                    text_color="#FF0000"
                )
        else:
            self.model_status.configure(
                text="⚠️ Modèle non trouvé (lancez train.py)",
                text_color="#FFA500"
            )
    
    def load_image(self):
        """Charge une image depuis le disque"""
        file_path = filedialog.askopenfilename(
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp"),
                ("Tous les fichiers", "*.*")
            ]
        )
        
        if file_path:
            self.current_image = cv2.imread(file_path)
            self.display_image(self.current_image)
            self.result_label.configure(text="Image chargée. Cliquez sur 'Analyser'")
            self.confidence_bar.set(0)
    
    def display_image(self, image):
        """Affiche l'image dans le canvas"""
        if image is None:
            return
        
        # Redimensionner pour le canvas
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(image_rgb)
        
        # Obtenir la taille du canvas
        canvas_width = self.canvas.winfo_width() if self.canvas.winfo_width() > 0 else 800
        canvas_height = self.canvas.winfo_height() if self.canvas.winfo_height() > 0 else 500
        
        # Redimensionner proportionnellement
        img.thumbnail((canvas_width - 20, canvas_height - 20), Image.Resampling.LANCZOS)
        
        self.photo = ImageTk.PhotoImage(img)
        
        # Centrer l'image
        x = (canvas_width - self.photo.width()) // 2
        y = (canvas_height - self.photo.height()) // 2
        
        self.canvas.delete("all")
        self.canvas.create_image(x, y, anchor="nw", image=self.photo)
    
    def predict_current_image(self):
        """Analyse l'image courante"""
        if self.current_image is None:
            messagebox.showwarning("Attention", "Veuillez d'abord charger une image ou démarrer la webcam")
            return
        
        if self.model is None:
            messagebox.showerror("Erreur", "Modèle non chargé. Lancez d'abord train.py")
            return
        
        # Désactiver le bouton pendant l'analyse
        self.btn_predict.configure(state="disabled", text="🔍 Analyse en cours...")
        
        # Lancer l'analyse dans un thread
        thread = threading.Thread(target=self.perform_prediction)
        thread.start()
    
    def perform_prediction(self):
        """Effectue la prédiction"""
        try:
            # Prétraitement
            img_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img_rgb).resize((224, 224))
            
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            
            input_tensor = transform(img).unsqueeze(0)
            
            # Prédiction
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                predicted_class = torch.argmax(probabilities).item()
                confidence = probabilities[predicted_class].item()
            
            class_name = self.classes[predicted_class]
            
            # Mettre à jour l'interface (dans le thread principal)
            self.window.after(0, self.update_results, class_name, confidence, probabilities.numpy())
            
        except Exception as e:
            self.window.after(0, lambda: messagebox.showerror("Erreur", f"Erreur lors de l'analyse: {str(e)}"))
        finally:
            self.window.after(0, lambda: self.btn_predict.configure(state="normal", text="🔍 Analyser"))
    
    def update_results(self, class_name, confidence, probabilities):
        """Met à jour l'affichage des résultats"""
        label_text = self.labels[class_name]
        color = self.colors[class_name]
        
        self.result_label.configure(text=label_text, text_color=color)
        self.confidence_label.configure(text=f"Confiance: {confidence:.1%}")
        self.confidence_bar.set(confidence)
        
        # Mettre à jour les barres de probabilités
        for i, (label, bar, value) in enumerate(self.prob_bars):
            class_label = self.labels[self.classes[i]]
            prob = probabilities[i]
            label.configure(text=f"{class_label[:25]}")
            bar.set(prob)
            value.configure(text=f"{prob:.1%}")
    
    def toggle_webcam(self):
        """Active/Désactive la webcam"""
        if not self.is_webcam_running:
            self.start_webcam()
        else:
            self.stop_webcam()
    
    def start_webcam(self):
        """Démarre la webcam"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Erreur", "Impossible d'ouvrir la webcam")
            return
        
        self.is_webcam_running = True
        self.btn_webcam.configure(text="⏹️ Arrêter Webcam", fg_color="#DC3545", hover_color="#A71D2A")
        self.update_webcam()
    
    def stop_webcam(self):
        """Arrête la webcam"""
        self.is_webcam_running = False
        if self.cap:
            self.cap.release()
        self.btn_webcam.configure(text="🎥 Démarrer Webcam", fg_color="#2C7A47", hover_color="#1E5A35")
    
    def update_webcam(self):
        """Met à jour le flux webcam"""
        if self.is_webcam_running and self.cap:
            ret, frame = self.cap.read()
            if ret:
                self.current_image = frame
                self.display_image(frame)
                
                # Analyse automatique si souhaitée
                if self.model:
                    # Optionnel: analyse auto toutes les X frames
                    pass
            
            # Rappeler la fonction
            self.window.after(30, self.update_webcam)
    
    def save_result(self):
        """Sauvegarde le résultat de l'analyse"""
        if self.current_image is None:
            messagebox.showwarning("Attention", "Aucune image à sauvegarder")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"result_{timestamp}.jpg"
        
        cv2.imwrite(filename, self.current_image)
        
        # Sauvegarder aussi le rapport
        report_file = f"report_{timestamp}.txt"
        with open(report_file, 'w') as f:
            f.write(f"Analyse Banana Detector\n")
            f.write(f"Date: {datetime.now()}\n")
            f.write(f"Résultat: {self.result_label.cget('text')}\n")
            f.write(f"Confiance: {self.confidence_label.cget('text')}\n")
        
        messagebox.showinfo("Succès", f"Résultat sauvegardé:\n{filename}\n{report_file}")
    
    def run(self):
        """Lance l'application"""
        self.window.mainloop()

if __name__ == "__main__":
    app = BananaDetectorGUI()
    app.run()
