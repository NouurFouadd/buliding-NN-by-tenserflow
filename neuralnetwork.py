# ===============================
# Fashion MNIST Classification
# Neural Network using TensorFlow Keras
# ===============================

# 1️⃣ Import libraries
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical

# 2️⃣ Load the dataset
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
print("Training data shape:", x_train.shape)
print("Test data shape:", x_test.shape)

# 3️⃣ Display some sample images
plt.figure(figsize=(5,5))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')
plt.show()

# 4️⃣ Preprocess the data
x_train = x_train / 255.0  # Normalize pixel values to [0,1]
x_test = x_test / 255.0
y_train = to_categorical(y_train, 10)  # One-hot encode labels
y_test = to_categorical(y_test, 10)

# 5️⃣ Build the neural network model
model = Sequential([
    Flatten(input_shape=(28,28)),  # Flatten 28x28 images into 784-element vectors
    Dense(128, activation='relu'), # Hidden layer with 128 neurons
    Dense(64, activation='relu'),  # Hidden layer with 64 neurons
    Dense(10, activation='softmax') # Output layer for 10 classes
])

# 6️⃣ Compile the model
model.compile(
    optimizer='adam',                  # Adam optimizer
    loss='categorical_crossentropy',   # Multi-class classification loss
    metrics=['accuracy']               # Track accuracy
)

# 7️⃣ Train the model
history = model.fit(
    x_train, y_train,
    epochs=15,         # Number of epochs
    batch_size=32,     # Batch size
    validation_split=0.2  # Use 20% of training data for validation
)

# 8️⃣ Evaluate the model on test data
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc*100:.2f}%")

# 9️⃣ Plot training history
plt.figure(figsize=(12,5))
# Accuracy plot
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train_accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
# Loss plot
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 🔟 Test the model on a random image
idx = np.random.randint(0, len(x_test))
img = x_test[idx]
plt.imshow(img, cmap='gray')
plt.title(f"True Label: {np.argmax(y_test[idx])}")
plt.show()

pred = model.predict(img.reshape(1,28,28))
print("Predicted Label:", np.argmax(pred))
