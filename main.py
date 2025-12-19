"""
PROJECT: Movie Classifier
NAME: Carter Ng-Yu
DATE: 12/18/25
FILE: main.py
MODEL: EfficientNetV2B2
INPUT SIZE: 320x320
CLASSES: Interstellar, Memento, Oppenheimer, The Prestige
REGULARIZATION: L2 (1e-3, 1e-4), Dropout (0.6, 0.4), Data Augmentation, TTA
SUMMARY: This file contains the main function that allows for the user to
         interact with the model and provide it file paths to videos for the
         model to guess. The user selects "1" to guess a video and then provides
         the file path to the video, allowing the model to classify which
         Christopher Nolan movie the video is from.
"""

import trainer
import predicter
import tensorflow as tf
import keras_cv

"""
    main():

    Handles input from the user and the calling of the predicter.py module
    to classify provided movie clips out of my 4 favorite Christopher Nolan
    movies, Interstallar, Memento, Oppenheimer, and The Prestige.

    Args:
        none.

    Returns:
        0
"""
def main():
    
    # Set initial settings
    IMG_SIZE = (320, 320)
    BATCH_SIZE = 32
    MODEL_PATH = "movie_classifier5.keras"
    VIDEO_PATH = "OPTTest.mp4"
    CLASS_NAMES = ['Interstellar', 'Memento', 'Oppenheimer', 'The_Prestige']
    
    # Print Command Options
    print("Commands:")
    print("To Predict a Movie: 1")
    print("To Quit: 0")
    command = 2

    # Command Loop
    while (command != 0):
        command = int(input("Enter a Command: "))
        if (command == 1):
            VIDEO_PATH = input("Enter video file path: ")
            model = tf.keras.models.load_model(
            "movie_classifier.keras",
            custom_objects={'RandomCutout': keras_cv.layers.RandomCutout}
            )

            movie, conf = predicter.predict_video(
                model, 
                "OPTTest.mp4", 
                CLASS_NAMES, 
                IMG_SIZE
            )
            
            print(f"Prediction: {movie}", f"\nConfidence: ({conf*100:.2f}%)")
        elif (command == 0):
            return 0
        else:
            print("Unrecognized Command")
            print("Commands:")
            print("To Retrain Model: 1")
            print("To Predict a Movie: 2")
            print("To Quit: 3")
            

if __name__ == "__main__":
    main()