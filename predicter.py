"""
PROJECT: Movie Classifier
NAME: Carter Ng-Yu
DATE: 12/18/25
FILE: predicter.py
MODEL: EfficientNetV2B2
INPUT SIZE: 320x320
CLASSES: Interstellar, Memento, Oppenheimer, The Prestige
REGULARIZATION: L2 (1e-3, 1e-4), Dropout (0.6, 0.4), Data Augmentation, TTA
SUMMARY: This file contains the prediction functions that allow main to use the
         saved model and predict which Christopher Nolan movie the video is
         from. This file takes advantage of sampling many frames from the video
         to average out many predictions to get a more accurate classification.
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

"""
    tta_predict():

    Performs Test-Time Augmentation (TTA) on a single image array. I.E. predicts
    on multiple versions of the same frame by augmenting the frame. Averages the
    results of the predictions to get a more accurate result.

    Args:
        model: The trained Keras model.
        img_array: A 4D numpy array representing a single image
        data_augmentation: The Keras Sequential layer used to apply random 
                           transformations.
        n: The number of augmented versions to create and predict on.

    Returns:
        A 1D numpy array containing the averaged probability distribution across
        n predictions.
"""
def tta_predict(model, img_array, data_augmentation, n=5):
    preds = []
    for _ in range(n):
        # Apply augmentation with training=True to ensure random variations
        aug = data_augmentation(img_array, training=True)
        aug = preprocess_input(aug)
        pred = model.predict(aug, verbose=0)
        preds.append(pred)
    return np.mean(preds, axis=0)

"""
    predict_video():

    Samples frames from a video file and returns the most likely class based 
    on averaged results.

    Args:
        model: The loaded keras model.
        video_path: The provided local path to the video file from the user.
        class_names: List of strings mapping index to movie titles.
        img_size: The (height, width) pixels the model was trained on (320x320).
        data_augmentation: Optional augmentation layer for TTA. If None, 
                           performs standard prediction.
        tta_n: Number of TTA passes per sampled frame.
        frame_skip: Interval of frames to skip to increase processing speed.

    Returns:
        A tuple containing:
            - movie_name (str): The predicted movie title.
            - confidence (float): The maximum probability score from the 
                                  averaged results.
    """
def predict_video(model, video_path, class_names, img_size, 
                  data_augmentation=None, tta_n=5, frame_skip=30):
    cap = cv2.VideoCapture(video_path)
    frame_preds = []
    frame_count = 0

    if not cap.isOpened():
        print(f"ERROR: Cannot open video file at: {video_path}")
        return "Error", 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Process only every Nth frame to save time
        if frame_count % frame_skip != 0:
            frame_count += 1
            continue

        # Prepare the frame for the model
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, img_size)
        frame_array = np.expand_dims(frame.astype(np.float32), 0)

        if data_augmentation is not None:
            # Use TTA for better accuracy on single frames
            frame_pred = tta_predict(model, frame_array, data_augmentation, 
                                     tta_n)
        else:
            # Standard single-pass prediction
            arr = preprocess_input(frame_array)
            frame_pred = model.predict(arr, verbose=0)

        frame_preds.append(frame_pred)
        frame_count += 1

    cap.release()

    if not frame_preds:
        return "No frames detected", 0.0

    # Average the predictions across all sampled frames for the final result
    video_pred = np.mean(frame_preds, axis=0)
    movie_name = class_names[np.argmax(video_pred)]
    confidence = np.max(video_pred)
    
    return movie_name, confidence