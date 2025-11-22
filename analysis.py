import tensorflow as tf
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ------------------------------
# 1. Simulated dataset (replace with real images if available)
# ------------------------------
num_samples = 500
img_height, img_width = 64, 64
num_classes = 2  # 0 = Non-recyclable, 1 = Recyclable

# Random images
X = np.random.rand(num_samples, img_height, img_width, 3).astype(np.float32)
y = np.random.randint(0, num_classes, size=(num_samples,))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------------------
# 2. Build lightweight CNN model
# ------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(16, (3,3), activation="relu", input_shape=(img_height, img_width, 3)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")  # binary classification
])

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])

# Train
model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

# Evaluate accuracy on test set
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc*100:.2f}%")

# ------------------------------
# 3. Convert to TensorFlow Lite
# ------------------------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # reduces model size
tflite_model = converter.convert()

with open("recycle_classifier.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model saved as recycle_classifier.tflite")

# ------------------------------
# 4. Test TFLite model on sample dataset
# ------------------------------
interpreter = tf.lite.Interpreter(model_path="recycle_classifier.tflite")
interpreter.allocate_tensors()

input_index = interpreter.get_input_details()[0]["index"]
output_index = interpreter.get_output_details()[0]["index"]

# Run predictions on test set
tflite_preds = []
for img in X_test:
    img = np.expand_dims(img, axis=0).astype(np.float32)
    interpreter.set_tensor(input_index, img)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_index)
    tflite_preds.append(int(pred > 0.5))

# Compute TFLite accuracy
tflite_acc = accuracy_score(y_test, tflite_preds)
print(f"TFLite Model Accuracy: {tflite_acc*100:.2f}%")
