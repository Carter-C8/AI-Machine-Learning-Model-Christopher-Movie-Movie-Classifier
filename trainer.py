"""
PROJECT: Movie Classifier
NAME: Carter Ng-Yu
DATE: 12/18/25
FILE: trainer.py
MODEL: EfficientNetV2B2
INPUT SIZE: 320x320
CLASSES: Interstellar, Memento, Oppenheimer, The Prestige
REGULARIZATION: L2 (1e-3, 1e-4), Dropout (0.6, 0.4), Data Augmentation, TTA
SUMMARY: This file contains the code that trains and creates the model, using
         images from Chirstopher Nolan Films to create the dataset. This model
         cannot be run without the dataset, but the code demonstrates the
         optimizations and thought-process of the training that created the
         model used in main.py and predicter.py.
"""

# IMPORTANT: MODEL CANNOT BE TRAINED WITHOUT DATASET

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B2
import keras_cv
import cv2
from sklearn.utils.class_weight import compute_class_weight
import os
from tensorflow.keras.preprocessing import image
import numpy as np
import predicter



# Set initial settings
img_size = (320, 320)
batch_size = 32
epochs_initial = 15

# Get the training set
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
   "dataset/train",
   image_size=img_size,
   batch_size=batch_size
)

# Get the class names
class_names = train_ds.class_names
print(class_names)

# Collect labels for all training images
train_labels = []
for idx, class_name in enumerate(class_names):
   class_dir = os.path.join("dataset/train", class_name)
   n_images = len([f for f in os.listdir(class_dir) if f.endswith(('.jpg', 
                                                                   '.jpeg', 
                                                                   '.png'))])
   train_labels.extend([idx] * n_images)
print("Unique training labels found:", np.unique(train_labels))

# Compute class weights to account for differeing sizes in dataset
class_weights_array = compute_class_weight(
   class_weight='balanced',
   classes=np.unique(train_labels),
   y=np.array(train_labels)
)
class_weights = dict(enumerate(class_weights_array))
print("Class weights:", class_weights)


# Preprocess Training Set
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

# Get the validation set
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
   "dataset/val",
   image_size=img_size,
   batch_size=batch_size
)

# Preprocess Validation Set
val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y))
val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

# Initialize Model
base_model = EfficientNetV2B2(
   include_top=False,
   input_shape=img_size + (3,),
   weights='imagenet'
)
base_model.trainable = False

# Data augmentation to compensate for overfitting
data_augmentation = tf.keras.Sequential([
   layers.RandomFlip("horizontal"),        
   layers.RandomRotation(0.15),               
   layers.RandomZoom(0.2),                    
   layers.RandomContrast(0.2),               
   layers.RandomBrightness(0.2),              
   layers.RandomTranslation(0.1, 0.1),        
   keras_cv.layers.RandomCutout(height_factor=0.2, width_factor=0.2)
], name="data_augmentation")

# Initialize Head and Custom Layers
inputs = layers.Input(shape=img_size + (3,))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(64, activation='relu', 
                 kernel_regularizer=regularizers.l2(1e-3))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.6)(x)

x = layers.Dense(64, activation='relu', 
                 kernel_regularizer=regularizers.l2(1e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)

outputs = layers.Dense(len(class_names), activation='softmax')(x)
model = models.Model(inputs=inputs, outputs=outputs)

# Define learning schedule and compile model
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
   initial_learning_rate=1e-4,
   decay_steps=1320
)

model.compile(
   optimizer=tf.keras.optimizers.Adam(lr_schedule),
   loss=tf.keras.losses.SparseCategoricalCrossentropy(),
   metrics=['accuracy']
)

# Stop if validation is not improving
early_stop = tf.keras.callbacks.EarlyStopping(
   monitor='val_loss',
   patience=2,
   restore_best_weights=True
)

# Training (No fine-tuning as it only lowers validation accuracy and loss)
history = model.fit(
   train_ds,
   validation_data=val_ds,
   epochs=epochs_initial,
   callbacks=[early_stop],
   class_weight=class_weights
)

# Call predicter.py module to classify video file
movie, conf = predicter.predict_video(
    model, 
    "OPTTest.mp4", 
    class_names, 
    img_size
    )      
print(f"Prediction: {movie}", f"\nConfidence: ({conf*100:.2f}%)")

# Save the trained model for the Predicter.py model to load and use
model.save("movie_classifier.keras")
