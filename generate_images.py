import cv2
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A
import tensorflow as tf
from tensorflow.keras import layers, models
import visualkeras
from PIL import Image

# --- 1. LOAD IMAGE FROM DATASET ---
def load_dataset_image(image_path):
    """
    Loads a real image from your dataset, converts to grayscale, 
    and resizes it to the model's input size (64x64).
    """
    # Load image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise FileNotFoundError(f"Could not find image at {image_path}. Please check the path.")
    
    # Resize to match the DCNN input shape defined in your paper
    img_resized = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    
    return img_resized.astype(np.uint8)

# --- FIGURE 5: DCNN ARCHITECTURE ---
def generate_fig_5():
    """Generates the 3D Layered View of the DCNN Architecture"""
    model = models.Sequential([
        layers.Input(shape=(64, 64, 1), name="Input_64x64"),
        layers.Conv2D(32, (3, 3), activation='relu', name="Conv1"),
        layers.MaxPooling2D((2, 2), name="MaxPool1"),
        layers.Conv2D(64, (3, 3), activation='relu', name="Conv2"),
        layers.Conv2D(128, (3, 3), activation='relu', name="Conv3"),
        layers.Dropout(0.5, name="Dropout"),
        layers.Flatten(),
        layers.Dense(256, activation='relu', name="Dense"),
        layers.Dense(71, activation='softmax', name="Output_71")
    ])

    # Patch for Keras 3 / TensorFlow 2.16+ attribute error
    model.save('vatteluthu_architecture.h5')
    print("Step 5: Model saved as 'vatteluthu_architecture.h5'. Upload this to Netron.app for Fig 5!")
    for layer in model.layers:
        if not hasattr(layer, 'output_shape'):
            layer.output_shape = layer.output.shape
    
    img = visualkeras.layered_view(model, legend=True, draw_volume=True)
    img.save('fig5_architecture.png')
    print("Successfully saved: fig5_architecture.png")
    return model

# --- FIGURE 3: SYNTHETIC AUGMENTATION ---
def generate_fig_3(real_glyph):
    """Simulates weathering on a real dataset character"""
    # Albumentations setup with fixed tuple parameters for Pydantic validation
    aug = A.Compose([
        A.GaussNoise(var_limit=(20.0, 60.0), p=1), 
        A.RandomShadow(
            shadow_roi=(0, 0.5, 1, 1), 
            num_shadows_limit=(1, 2), 
            p=1
        ), 
        A.Perspective(scale=(0.05, 0.08), p=1), 
        A.MultiplicativeNoise(multiplier=(0.9, 1.1), elementwise=True, p=1) 
    ])
    
    augmented = aug(image=real_glyph)['image']
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1); plt.imshow(real_glyph, cmap='gray'); plt.title("Original Dataset Sample")
    plt.subplot(1, 2, 2); plt.imshow(augmented, cmap='gray'); plt.title("Augmented (Synthetic Noise)")
    plt.tight_layout()
    plt.savefig('fig3_augmentation.png', dpi=300)
    print("Successfully saved: fig3_augmentation.png")
    return augmented

# --- FIGURE 4: PREPROCESSING PIPELINE ---
def generate_fig_4(noisy_img):
    """Visualizes the restoration pipeline: CLAHE -> Bilateral -> Otsu"""
    # 1. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl1 = clahe.apply(noisy_img)
    
    # 2. Bilateral Filter (The "Texture Melting" step mentioned in your paper)
    bilateral = cv2.bilateralFilter(cl1, 9, 75, 75)
    
    # 3. Otsu Binarization
    _, binary = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 4, 1); plt.imshow(noisy_img, cmap='gray'); plt.title("1. Noisy Field Input")
    plt.subplot(1, 4, 2); plt.imshow(cl1, cmap='gray'); plt.title("2. CLAHE Contrast")
    plt.subplot(1, 4, 3); plt.imshow(bilateral, cmap='gray'); plt.title("3. Bilateral Filter")
    plt.subplot(1, 4, 4); plt.imshow(binary, cmap='gray'); plt.title("4. Otsu Binary")
    plt.tight_layout()
    plt.savefig('fig4_preprocessing.png', dpi=300)
    print("Successfully saved: fig4_preprocessing.png")

# --- FIGURE 6: CONFIDENT MISCLASSIFICATION ---
def generate_fig_6(real_glyph):
    """Demonstrates a 'Pseudo-stroke' on a real character"""
    # We overlay a synthetic crack on a real character to show how it creates confusion
    err_img = real_glyph.copy()
    cv2.line(err_img, (10, 10), (50, 50), (40), 2) # Adding a fake 'fracture'
    
    plt.figure(figsize=(6, 6))
    plt.imshow(err_img, cmap='gray')
    plt.title("Figure 6: Confident Misclassification\n(Structural fracture mimicking a script feature)")
    plt.annotate('Pseudo-stroke (Fracture)', xy=(30, 30), xytext=(45, 10),
                 arrowprops=dict(facecolor='red', shrink=0.05), color='red', weight='bold')
    plt.axis('off')
    plt.savefig('fig6_error_analysis.png', dpi=300)
    print("Successfully saved: fig6_error_analysis.png")

if __name__ == "__main__":
    # --- CHANGE THIS PATH TO YOUR ACTUAL IMAGE FILE ---
    DATASET_IMAGE_PATH = "/home/madhankumar/Documents/Projects/Character_Recogniser_V2/data_set/5/Letter5_3.png" 
    
    try:
        print("--- Loading Real Dataset Image ---")
        real_sample = load_dataset_image(DATASET_IMAGE_PATH)
        
        # Generate Figures
        generate_fig_5()           # Architecture Diagram
        
        

        noisy_sample = generate_fig_3(real_sample) # Augmentation
        generate_fig_4(noisy_sample)               # Preprocessing
        
        
        
        generate_fig_6(real_sample)                # Error Analysis
        
        print("\nAll figures generated successfully using real dataset data.")
        
    except FileNotFoundError as e:
        print(e)
        print("\nTIP: Place a real Vatteluthu image in your folder and update 'DATASET_IMAGE_PATH'.")