import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv3D,
    MaxPooling3D,
    UpSampling3D
)



dataset = tfds.load(
    "moving_mnist",
    split="test",
    shuffle_files=True
)

print("Dataset Loaded Successfully!")




def preprocess(data):

    video = tf.cast(
        data["image_sequence"],
        tf.float32
    ) / 255.0

    
    X = video[:10]
    y = video[10:]

    return X, y


dataset = dataset.shuffle(1000)

dataset = dataset.take(1000).map(
    preprocess,
    num_parallel_calls=tf.data.AUTOTUNE
)



train_ds = dataset.take(800)
val_ds = dataset.skip(800)

train_ds = train_ds.batch(8).prefetch(
    tf.data.AUTOTUNE
)

val_ds = val_ds.batch(8).prefetch(
    tf.data.AUTOTUNE
)




model = Sequential([

    Conv3D(
        32,
        kernel_size=(3, 3, 3),
        activation="relu",
        padding="same",
        input_shape=(10, 64, 64, 1)
    ),

    MaxPooling3D(
        pool_size=(1, 2, 2)
    ),

    Conv3D(
        64,
        kernel_size=(3, 3, 3),
        activation="relu",
        padding="same"
    ),

    Conv3D(
        32,
        kernel_size=(3, 3, 3),
        activation="relu",
        padding="same"
    ),

    UpSampling3D(
        size=(1, 2, 2)
    ),

    Conv3D(
        1,
        kernel_size=(1, 1, 1),
        activation="sigmoid",
        padding="same"
    )

])




model.compile(
    optimizer="adam",
    loss="mean_squared_error",
    metrics=["mae"]
)

model.summary()




history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)




loss, mae = model.evaluate(val_ds)

print("Test Loss:", loss)
print("Test MAE:", mae)




model.save("CNN_3D_Model.keras")

print("Model Saved Successfully!")




for X_batch, y_batch in val_ds.take(1):

    predictions = model.predict(X_batch)

    actual_video = y_batch[0].numpy()
    predicted_video = predictions[0]

   

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(actual_video[0, :, :, 0], cmap="gray")
    plt.title("Actual Future Frame")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(predicted_video[0, :, :, 0], cmap="gray")
    plt.title("Predicted Future Frame")
    plt.axis("off")

    plt.show()




plt.plot(history.history["loss"], label="Training Loss")

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("3D CNN Loss")

plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.legend()
plt.show()