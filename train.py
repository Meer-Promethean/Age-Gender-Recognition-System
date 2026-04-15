import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.models import Model

# Path to dataset
DATASET_PATH = "dataset/"

IMG_SIZE = 64

images = []
ages = []
genders = []

# -------------------------------
# Load and preprocess dataset
# -------------------------------
for img_name in os.listdir(DATASET_PATH):
    try:
        # Extract labels from filename
        age = int(img_name.split('_')[0])
        gender = int(img_name.split('_')[1])

        img_path = os.path.join(DATASET_PATH, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        # img = img / 255.0
        img = (img / 255.0).astype('float32')

        images.append(img)
        ages.append(age)
        genders.append(gender)

    except:
        continue

images = np.array(images)
ages = np.array(ages)
genders = np.array(genders)

# -------------------------------
# Convert age to classes
# -------------------------------
def age_to_class(age):
    if age <= 10: return 0
    elif age <= 20: return 1
    elif age <= 30: return 2
    elif age <= 40: return 3
    elif age <= 50: return 4
    else: return 5

age_classes = np.array([age_to_class(a) for a in ages])
age_classes = to_categorical(age_classes, num_classes=6)

# -------------------------------
# Train-test split
# -------------------------------
X_train, X_test, y_age_train, y_age_test, y_gender_train, y_gender_test = train_test_split(
    images, age_classes, genders, test_size=0.2, random_state=42
)

# -------------------------------
# Build CNN model
# -------------------------------
input_layer = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = Conv2D(32, (3,3), activation='relu')(input_layer)
x = MaxPooling2D(2,2)(x)

x = Conv2D(64, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)

x = Conv2D(128, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)

x = Flatten()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)

# Age output
age_output = Dense(6, activation='softmax', name='age_output')(x)

# Gender output
gender_output = Dense(1, activation='sigmoid', name='gender_output')(x)

model = Model(inputs=input_layer, outputs=[age_output, gender_output])

# -------------------------------
# Compile model
# -------------------------------
model.compile(
    optimizer='adam',
    loss={
        'age_output': 'categorical_crossentropy',
        'gender_output': 'binary_crossentropy'
    },
    metrics={
        'age_output': 'accuracy',
        'gender_output': 'accuracy'
    }
)

# -------------------------------
# Train model
# -------------------------------
model.fit(
    X_train,
    {
        'age_output': y_age_train,
        'gender_output': y_gender_train
    },
    validation_data=(
        X_test,
        {
            'age_output': y_age_test,
            'gender_output': y_gender_test
        }
    ),
    epochs=20,
    batch_size=32
)

# -------------------------------
# Save model
# -------------------------------
model.save("age_gender_model.h5")

print(" Model training complete and saved!")