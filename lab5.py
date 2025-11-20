from keras.src.legacy.preprocessing.image import ImageDataGenerator
from tensorflow.keras import Model, regularizers
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, Activation, MaxPooling2D, AveragePooling2D,
    GlobalAveragePooling2D, GlobalMaxPooling2D, Dense, Dropout, Concatenate
)
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import os
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from keras.models import load_model
import json
from keras.preprocessing.image import load_img, img_to_array
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

IMG_SIZE = 299
BATCH_SIZE = 32
EPOCHS = 25
DATA_DIR = "dataset"
SAVED_DIR = "saved_models"
TEST_DIR = "test_images"
os.makedirs(SAVED_DIR, exist_ok=True)
SEED = 42

MODEL_PATH = os.path.join(SAVED_DIR, "best_model.h5")
HISTORY_PATH = os.path.join(SAVED_DIR, "history.json")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    seed=SEED,
    shuffle=True
)

val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    seed=SEED,
    shuffle=False
)

def conv_bn_relu(x, filters, kernel_size, strides=(1,1), padding='same', use_bias=False):
    x = Conv2D(filters, kernel_size, strides=strides, padding=padding, use_bias=use_bias,
               kernel_regularizer=regularizers.l2(0.0001))(x)
    x = BatchNormalization(axis=-1)(x)
    x = Activation('relu')(x)
    return x

def stem(inputs):
    x = conv_bn_relu(inputs, 32, (3,3), strides=(2,2), padding='valid')
    x = conv_bn_relu(x, 32, (3,3), padding='valid')
    x = conv_bn_relu(x, 64, (3,3))
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    x = conv_bn_relu(x, 80, (1,1), padding='valid')
    x = conv_bn_relu(x, 192, (3,3), padding='valid')
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    return x


def inception_a(x):
    branch1 = conv_bn_relu(x, 64, (1,1))

    branch2 = conv_bn_relu(x, 48, (1,1))
    branch2 = conv_bn_relu(branch2, 64, (3,3))
    branch2 = conv_bn_relu(branch2, 64, (3,3))

    branch3 = conv_bn_relu(x, 64, (1,1))
    branch3 = conv_bn_relu(branch3, 96, (3,3))
    branch3 = conv_bn_relu(branch3, 96, (3,3))
    branch3 = conv_bn_relu(branch3, 96, (3,3))

    branch_pool = AveragePooling2D((3,3), strides=(1,1), padding='same')(x)
    branch_pool = conv_bn_relu(branch_pool, 32, (1,1))

    out = Concatenate(axis=-1)([branch1, branch2, branch3, branch_pool])
    return out

def reduction_a(x):
    branch1 = conv_bn_relu(x, 384, (3,3), strides=(2,2), padding='valid')

    branch2 = conv_bn_relu(x, 64, (1,1))
    branch2 = conv_bn_relu(branch2, 96, (3,3))
    branch2 = conv_bn_relu(branch2, 96, (3,3), strides=(2,2), padding='valid')

    branch3 = MaxPooling2D((3,3), strides=(2,2), padding='valid')(x)

    out = Concatenate(axis=-1)([branch1, branch2, branch3])
    return out

def inception_b(x):
    branch1 = conv_bn_relu(x, 192, (1,1))

    branch2 = conv_bn_relu(x, 128, (1,1))
    branch2 = conv_bn_relu(branch2, 160, (1,7))
    branch2 = conv_bn_relu(branch2, 192, (7,1))

    branch3 = conv_bn_relu(x, 128, (1,1))
    branch3 = conv_bn_relu(branch3, 128, (7,1))
    branch3 = conv_bn_relu(branch3, 128, (1,7))
    branch3 = conv_bn_relu(branch3, 192, (1,7))

    branch_pool = AveragePooling2D((3,3), strides=(1,1), padding='same')(x)
    branch_pool = conv_bn_relu(branch_pool, 192, (1,1))

    out = Concatenate(axis=-1)([branch1, branch2, branch3, branch_pool])
    return out

def reduction_b(x):
    branch1 = conv_bn_relu(x, 192, (1,1))
    branch1 = conv_bn_relu(branch1, 320, (3,3), strides=(2,2), padding='valid')

    branch2 = conv_bn_relu(x, 192, (1,1))
    branch2 = conv_bn_relu(branch2, 192, (1,7))
    branch2 = conv_bn_relu(branch2, 192, (7,1))
    branch2 = conv_bn_relu(branch2, 192, (3,3), strides=(2,2), padding='valid')

    branch3 = MaxPooling2D((3,3), strides=(2,2), padding='valid')(x)

    out = Concatenate(axis=-1)([branch1, branch2, branch3])
    return out

def inception_c(x):
    branch1 = conv_bn_relu(x, 320, (1,1))

    branch2 = conv_bn_relu(x, 384, (1,1))
    branch2a = conv_bn_relu(branch2, 384, (1,3))
    branch2b = conv_bn_relu(branch2, 384, (3,1))
    branch2 = Concatenate(axis=-1)([branch2a, branch2b])

    branch3 = conv_bn_relu(x, 448, (1,1))
    branch3 = conv_bn_relu(branch3, 384, (3,3))
    branch3a = conv_bn_relu(branch3, 384, (1,3))
    branch3b = conv_bn_relu(branch3, 384, (3,1))
    branch3 = Concatenate(axis=-1)([branch3a, branch3b])

    branch_pool = AveragePooling2D((3,3), strides=(1,1), padding='same')(x)
    branch_pool = conv_bn_relu(branch_pool, 192, (1,1))

    out = Concatenate(axis=-1)([branch1, branch2, branch3, branch_pool])
    return out

def build_inception_v3(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inp = Input(shape=input_shape)

    x = stem(inp)

    x = inception_a(x)
    x = inception_a(x)
    x = inception_a(x)

    x = reduction_a(x)

    x = inception_b(x)
    x = inception_b(x)
    x = inception_b(x)
    x = inception_b(x)

    x = reduction_b(x)

    x = inception_c(x)
    x = inception_c(x)

    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=inp, outputs=output, name='InceptionV3_custom')
    return model

num_classes = len(train_generator.class_indices)

if os.path.exists(MODEL_PATH):
    print("Модель знайдена")
    model = load_model(MODEL_PATH)
else:
    print("Модель не знайдена, починаємо тренування")
    model = build_inception_v3()
    model.summary()
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    checkpoint = ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    early_stop = EarlyStopping(monitor='val_loss', patience=5, verbose=1, restore_best_weights=True)
    reduleOr=ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=[checkpoint, early_stop, reduleOr]
    )

    with open(HISTORY_PATH, "w") as f:
        json.dump(history.history, f)
    print("Історію тренування збережено:", HISTORY_PATH)

loss, accuracy = model.evaluate(val_generator)
print(f"Точність на валідації: {accuracy:.4f}")
print(f"Втрати (Loss): {loss:.4f}")

if os.path.exists(HISTORY_PATH):
    with open(HISTORY_PATH, "r") as f:
        history = json.load(f)

    acc = history['accuracy']
    val_acc = history['val_accuracy']
    loss_history = history['loss']
    val_loss = history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Точність на тренуванні')
    plt.plot(epochs_range, val_acc, label='Точність на валідації')
    plt.legend()
    plt.title('Графік точності')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss_history, label='Втрати на тренуванні')
    plt.plot(epochs_range, val_loss, label='Втрати на валідації')
    plt.legend()
    plt.title('Графік втрат')
    plt.show()



val_generator.reset()
y_pred = model.predict(val_generator)
y_pred_classes = (y_pred > 0.5).astype(int).reshape(-1)
y_true = val_generator.classes
labels = list(train_generator.class_indices.keys())

print("\n=== Звіт класифікації на валідації ===")
print(classification_report(y_true, y_pred_classes, target_names=labels))
print("Accuracy:", accuracy_score(y_true, y_pred_classes))
print("Precision:", precision_score(y_true, y_pred_classes, average='macro'))
print("Recall:", recall_score(y_true, y_pred_classes, average='macro'))
print("F1 Score:", f1_score(y_true, y_pred_classes, average='macro'))

cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(8, 8))
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Матриця помилок')
plt.colorbar()
plt.xticks(np.arange(len(labels)), labels, rotation=45)
plt.yticks(np.arange(len(labels)), labels)
plt.ylabel('Справжній клас')
plt.xlabel('Передбачений клас')
plt.show()

class_labels = {0: list(train_generator.class_indices.keys())[0],
                1: list(train_generator.class_indices.keys())[1]}

def predict_and_show(model, img_path, target_size=(IMG_SIZE, IMG_SIZE)):
    img = load_img(img_path, target_size=target_size)
    x = img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    pred = model.predict(x)[0][0]

    top_idx = int(pred > 0.5)
    top_label = class_labels[top_idx]
    top_conf = pred*100 if top_idx == 1 else (1-pred)*100

    print(f"\n{os.path.basename(img_path)}")
    print(f"  {class_labels[0]}: {(1-pred)*100:.2f}%")
    print(f"  {class_labels[1]}: {pred*100:.2f}%")
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Predicted: {top_label} ({top_conf:.2f}%)")
    plt.show()

for file in os.listdir(TEST_DIR):
    path = os.path.join(TEST_DIR, file)
    if os.path.isfile(path):
        predict_and_show(model, path)