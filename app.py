import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import numpy as np
from numpy.linalg import norm
import os
import pickle


model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False
model = tensorflow.keras.Sequential([
    model,
    GlobalAveragePooling2D()
])

# print(model.summary())


def extract_features(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img_array)
    result = model.predict(preprocessed_img, verbose=0).flatten()
    normalized_result = result / norm(result)
    return normalized_result


# Only pick up actual image files, skip stray files like .DS_Store, .txt, etc.
valid_extensions = ('.jpg', '.jpeg', '.png', '.webp')
filenames = [
    os.path.join('images', file)
    for file in os.listdir('images')
    if file.lower().endswith(valid_extensions)
]

# print(len(filenames))
# print(filenames[0:5])

feature_list = []

for file in filenames:
    try:
        feature_list.append(extract_features(file, model))
    except Exception as e:
        print(f"Skipping {file}: {e}")

# print(np.array(feature_list).shape)
pickle.dump(feature_list, open('embeddings.pkl', 'wb'))
pickle.dump(filenames, open('filenames.pkl', 'wb'))