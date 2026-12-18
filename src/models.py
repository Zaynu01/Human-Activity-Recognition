"""Keras builders for the CNN and residual TCN used in the project."""

def build_cnn(keras, input_shape, n_classes=18, dropout=0.30):
    return keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.Conv1D(32, 5, padding="same", activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(64, 5, padding="same", activation="relu"),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(n_classes, activation="softmax"),
    ], name="cnn_v2")


def build_tcn(keras, input_shape, n_classes=18, dropout=0.30, blocks=5):
    inputs = keras.Input(shape=input_shape)
    x = inputs
    for dilation in [1, 2, 4, 8, 16][:blocks]:
        shortcut = x if x.shape[-1] == 32 else keras.layers.Conv1D(32, 1, padding="same")(x)
        for _ in range(2):
            x = keras.layers.Conv1D(32, 3, dilation_rate=dilation, padding="same", activation="relu")(x)
            x = keras.layers.Dropout(dropout)(x)
        x = keras.layers.Add()([x, shortcut])
        x = keras.layers.ReLU()(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="tcn_v2")
