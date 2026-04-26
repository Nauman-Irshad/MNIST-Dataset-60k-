Saved Keras models:
  - model\lenet5_100_original.keras  (trained on 100 images from img/)
  - model\lenet5_500_augmented.keras   (trained on 500 augmented images)

Load example:
  import tensorflow as tf
  m = tf.keras.models.load_model(r'model\lenet5_100_original.keras')
