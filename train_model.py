import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization, Input
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "processed_dataset"
MODEL_DIR = BASE_DIR / "model"
PLOTS_DIR = BASE_DIR / "plots"
IMG_WIDTH = 128
IMG_HEIGHT = 128
IMG_SIZE = (IMG_WIDTH, IMG_HEIGHT)
INPUT_SHAPE = (IMG_WIDTH, IMG_HEIGHT, 3)  
BATCH_SIZE = 16
EPOCHS = 50         
LEARNING_RATE = 0.0001
CLASS_NAMES = ['fake', 'real']  
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
def create_data_generators():
    print("\n[STEP 1] Creating Data Generators...")
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,              
        rotation_range=20,                 
        width_shift_range=0.2,             
        height_shift_range=0.2,            
        shear_range=0.15,                  
        zoom_range=0.2,                    
        horizontal_flip=True,              
        brightness_range=[0.8, 1.2],       
        fill_mode='reflect'                
    )
    val_test_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0               
    )
    train_gen = train_datagen.flow_from_directory(
        DATASET_DIR / "train",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',               
        classes=CLASS_NAMES,
        shuffle=True,
        seed=42
    )
    val_gen = val_test_datagen.flow_from_directory(
        DATASET_DIR / "validation",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASS_NAMES,
        shuffle=False
    )
    test_gen = val_test_datagen.flow_from_directory(
        DATASET_DIR / "test",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASS_NAMES,
        shuffle=False
    )
    print(f"  Training samples:   {train_gen.samples}")
    print(f"  Validation samples: {val_gen.samples}")
    print(f"  Test samples:       {test_gen.samples}")
    print(f"  Class indices:      {train_gen.class_indices}")
    return train_gen, val_gen, test_gen
def build_cnn_model():
    print("\n[STEP 2] Building CNN Model...")
    model = Sequential([
        Input(shape=INPUT_SHAPE),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),  
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),  
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    model.summary()
    return model
def get_callbacks():
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_model.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    return callbacks
def plot_training_history(history):
    print("\n[STEP 4] Generating Training Plots...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history['accuracy'], label='Training Accuracy',
                 color='#2ecc71', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy',
                 color='#e74c3c', linewidth=2, linestyle='--')
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])
    axes[1].plot(history.history['loss'], label='Training Loss',
                 color='#3498db', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation Loss',
                 color='#e67e22', linewidth=2, linestyle='--')
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "training_history.png"), dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"  -> Saved: {PLOTS_DIR / 'training_history.png'}")
def plot_confusion_matrix(y_true, y_pred):
    print("\n[STEP 5] Generating Confusion Matrix...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['FAKE', 'REAL'],
                yticklabels=['FAKE', 'REAL'],
                annot_kws={'size': 16})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "confusion_matrix.png"), dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"  -> Saved: {PLOTS_DIR / 'confusion_matrix.png'}")
def evaluate_model(model, test_gen):
    print("\n[STEP 5] Evaluating Model on Test Set...")
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()
    y_true = test_gen.classes
    test_accuracy = accuracy_score(y_true, y_pred)
    print(f"\n  [OK] Test Accuracy: {test_accuracy * 100:.2f}%")
    print("\n" + "=" * 50)
    print(" CLASSIFICATION REPORT")
    print("=" * 50)
    report = classification_report(
        y_true, y_pred,
        target_names=['FAKE', 'REAL'],
        digits=4
    )
    print(report)
    with open(str(PLOTS_DIR / "classification_report.txt"), 'w') as f:
        f.write("FAKE CURRENCY DETECTION - CLASSIFICATION REPORT\n")
        f.write("=" * 50 + "\n")
        f.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n\n")
        f.write(report)
    print(f"  -> Saved: {PLOTS_DIR / 'classification_report.txt'}")
    plot_confusion_matrix(y_true, y_pred)
    return test_accuracy
def train():
    print("=" * 60)
    print(" FAKE CURRENCY DETECTION SYSTEM")
    print(" CNN Model Training Pipeline")
    print("=" * 60)
    if not DATASET_DIR.exists():
        print("[ERROR] Dataset directory not found!")
        print("        Run 'python prepare_dataset.py' first.")
        sys.exit(1)
    train_gen, val_gen, test_gen = create_data_generators()
    model = build_cnn_model()
    print("\n[STEP 3] Training the CNN Model...")
    print(f"  Epochs: {EPOCHS} (with early stopping)")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print("-" * 60)
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=get_callbacks(),
        verbose=1
    )
    plot_training_history(history)
    test_accuracy = evaluate_model(model, test_gen)
    final_model_path = MODEL_DIR / "fake_currency_detector.h5"
    model.save(str(final_model_path))
    print(f"\n[STEP 6] Final model saved: {final_model_path}")
    saved_model_path = MODEL_DIR / "saved_model"
    model.save(str(saved_model_path))
    print(f"  SavedModel format: {saved_model_path}")
    print("\n" + "=" * 60)
    print(" TRAINING COMPLETE - SUMMARY")
    print("=" * 60)
    best_train_acc = max(history.history['accuracy']) * 100
    best_val_acc = max(history.history['val_accuracy']) * 100
    print(f"  Best Training Accuracy:   {best_train_acc:.2f}%")
    print(f"  Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"  Test Accuracy:            {test_accuracy * 100:.2f}%")
    print(f"  Epochs Trained:           {len(history.history['loss'])}")
    print(f"  Model File:               {final_model_path}")
    print("=" * 60)
if __name__ == '__main__':
    train()
