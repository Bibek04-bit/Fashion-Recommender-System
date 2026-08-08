import pickle
import numpy as np
import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalAveragePooling2D
from numpy.linalg import norm
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
import cv2
import matplotlib.pyplot as plt

feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
filenames = pickle.load(open('filenames.pkl', 'rb'))

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False
model = tensorflow.keras.Sequential([
    model,
    GlobalAveragePooling2D()
])


img = image.load_img('sample/shirt.jpg', target_size=(224, 224))
img_array = image.img_to_array(img)
expanded_img_array = np.expand_dims(img_array, axis=0)
preprocessed_img = preprocess_input(expanded_img_array)
result = model.predict(preprocessed_img, verbose=0).flatten()
normalized_result = result / norm(result)

neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
neighbors.fit(feature_list)

distances, indices = neighbors.kneighbors([normalized_result])

print(indices)

# Display the 6 nearest matches in a single figure using matplotlib
# (cv2.imshow needs a GUI backend that's often unavailable on WSL/headless setups)
fig, axes = plt.subplots(1, len(indices[0]), figsize=(15, 3))

for ax, file_idx in zip(axes, indices[0][1:6]):
    temp_img = cv2.imread(filenames[file_idx])
    temp_img = cv2.cvtColor(temp_img, cv2.COLOR_BGR2RGB)  # cv2 loads as BGR, matplotlib expects RGB
    ax.imshow(temp_img)
    ax.axis('off')

plt.tight_layout()
plt.show()