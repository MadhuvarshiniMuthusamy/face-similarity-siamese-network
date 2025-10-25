from tensorflow.keras import layers, models, backend as K

def build_base_network(input_shape):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dense(64, activation='sigmoid')(x)
    model = models.Model(inputs, x)
    return model

def build_siamese_model(input_shape):
    base_network = build_base_network(input_shape)
    input_a = layers.Input(shape=input_shape)
    input_b = layers.Input(shape=input_shape)

    processed_a = base_network(input_a)
    processed_b = base_network(input_b)

    def l1_distance(vectors):
        x, y = vectors
        return K.abs(x - y)

    distance = layers.Lambda(l1_distance)([processed_a, processed_b])
    outputs = layers.Dense(1, activation="sigmoid")(distance)
    model = models.Model(inputs=[input_a, input_b], outputs=outputs)
    return model
