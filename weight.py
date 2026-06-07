import tensorflow as tf

model = tf.keras.models.load_model(
    "mobilenetv2_finetuned_model.h5",
    compile=False
)

model.save_weights("model.weights.h5")

print("Done")