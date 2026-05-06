# ==========================================================
# TASK 1 – Derm7pt Classification with Full Improvements, Hierarchical & Ensemble
# Applied Computer Vision – Case Study
# ==========================================================

import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample

# ===============================
# CONFIGURATION
# ===============================

DATASET_PATH = "/Users/namburunainavismi/Downloads/release_v0"
IMAGE_FOLDER = os.path.join(DATASET_PATH, "images")
META_FILE = os.path.join(DATASET_PATH, "meta", "meta.csv")

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4

# Check for GPU
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

# ===============================
# 1. CLASS GRANULARITY REDUCTION & METADATA PREP
# ===============================

print("Loading metadata...")
metadata = pd.read_csv(META_FILE)

# Simplify Diagnosis (Granularity Reduction)
def simplify_diagnosis(diag):
    diag = diag.strip().lower()
    if 'melanoma' in diag:
        return 'melanoma'
    return diag

metadata['diagnosis_granular'] = metadata['diagnosis'].apply(simplify_diagnosis)

# Hierarchical Mapping
malignant_classes = ['melanoma', 'basal cell carcinoma']
metadata['is_malignant'] = metadata['diagnosis_granular'].apply(lambda x: 1 if x in malignant_classes else 0)

# Encode Labels
le = LabelEncoder()
metadata['label'] = le.fit_transform(metadata['diagnosis_granular'])
num_classes = len(le.classes_)
print("Classes:", le.classes_)

# ===============================
# 2. FILTER RARE CLASSES
# ===============================
class_counts = metadata['diagnosis_granular'].value_counts()
valid_classes = class_counts[class_counts >= 10].index
metadata = metadata[metadata['diagnosis_granular'].isin(valid_classes)].copy()

# Re-encode after filtering
metadata['label'] = le.fit_transform(metadata['diagnosis_granular'])
num_classes = len(le.classes_)

# ===============================
# 3. OVERSAMPLING MINORITY CLASSES
# ===============================
max_samples = metadata['label'].value_counts().max()
print(f"Oversampling classes to ~{max_samples} samples...")

df_balanced = pd.DataFrame()
for label_idx in range(num_classes):
    df_class = metadata[metadata['label'] == label_idx]
    if len(df_class) == 0: continue
    
    if len(df_class) < max_samples:
        df_class_oversampled = resample(df_class, replace=True, n_samples=max_samples, random_state=42)
        df_balanced = pd.concat([df_balanced, df_class_oversampled])
    else:
        df_balanced = pd.concat([df_balanced, df_class.sample(max_samples, random_state=42)])

metadata = df_balanced.reset_index(drop=True)
print("Balanced Data Size:", len(metadata))

# Visualization
plt.figure(figsize=(10,5))
sns.countplot(x='diagnosis_granular', data=metadata)
plt.title("Class Distribution (Balanced)")
plt.show()

# ===============================
# DATA PIPELINE (OPTIMIZED)
# ===============================

# Add full path to metadata
metadata['path'] = metadata['derm'].apply(lambda x: os.path.join(IMAGE_FOLDER, x))

# Filter out missing files
metadata = metadata[metadata['path'].apply(os.path.exists)]

# Split DataFrames (stratified by granular label)
train_df, temp_df = train_test_split(metadata, test_size=0.3, stratify=metadata['label'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)

print(f"Train samples: {len(train_df)}")
print(f"Val samples:   {len(val_df)}")
print(f"Test samples:  {len(test_df)}")

def load_image_and_labels(path, label_granular, label_binary):
    # Read image file
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = img / 255.0  # Normalize
    
    # Prepare outputs dictionary
    labels = {
        'binary_output': label_binary,
        'granular_output': tf.one_hot(label_granular, num_classes)
    }
    return img, labels

def create_dataset(df, is_train=False):
    paths = df['path'].values
    labels_gran = df['label'].values
    labels_bin = df['is_malignant'].values
    
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels_gran, labels_bin))
    dataset = dataset.map(load_image_and_labels, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_train:
        dataset = dataset.shuffle(buffer_size=1000)
    
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    return dataset

train_ds = create_dataset(train_df, is_train=True)
val_ds = create_dataset(val_df, is_train=False)
test_ds = create_dataset(test_df, is_train=False)

# ===============================
# 4. DATA AUGMENTATION
# ===============================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.2),
])

# ===============================
# 5. FOCAL LOSS
# ===============================

def categorical_focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        cross_entropy = -y_true * K.log(y_pred)
        weight = alpha * y_true * K.pow((1 - y_pred), gamma)
        loss = weight * cross_entropy
        return K.sum(loss, axis=1)
    return focal_loss

# ===============================
# 6. MODEL BUILD
# ===============================

def create_hierarchical_model(base_model_name='mobilenet'):
    input_tensor = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = data_augmentation(input_tensor)

    if base_model_name == 'mobilenet':
        base = MobileNetV2(weights='imagenet', include_top=False, input_tensor=x)
    else:
        base = ResNet50(weights='imagenet', include_top=False, input_tensor=x)

    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)

    features = Dense(128, activation='relu')(x)
    
    # Outputs
    output_binary = Dense(1, activation='sigmoid', name='binary_output')(features)
    output_granular = Dense(num_classes, activation='softmax', name='granular_output')(features)

    model = Model(inputs=input_tensor, outputs=[output_binary, output_granular])
    return model

# 7. ENSEMBLE TRAINING
# Only training MobileNetV2 for speed if system is struggling, but code supports both.
# To help user, I will train both but be memory efficient.

print("\n--- Training MobileNetV2 ---")
model_mobilenet = create_hierarchical_model('mobilenet')
model_mobilenet.compile(
    optimizer=Adam(LEARNING_RATE),
    loss={'binary_output': 'binary_crossentropy', 'granular_output': categorical_focal_loss()},
    loss_weights={'binary_output': 0.3, 'granular_output': 1.0},
    metrics=['accuracy']
)

history_mob = model_mobilenet.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=1
)

print("\n--- Training ResNet50 ---")
model_resnet = create_hierarchical_model('resnet')
model_resnet.compile(
    optimizer=Adam(LEARNING_RATE),
    loss={'binary_output': 'binary_crossentropy', 'granular_output': categorical_focal_loss()},
    loss_weights={'binary_output': 0.3, 'granular_output': 1.0},
    metrics=['accuracy']
)

history_res = model_resnet.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=1
)

# ===============================
# 8. EVALUATION & GRAD-CAM
# ===============================

print("\nRunning Ensemble Evaluation...")

# Function to get predictions (since Dataset yields batches)
def get_predictions(model, dataset):
    # We need to concatenate all labels from the dataset to compare
    binary_preds = []
    granular_preds = []
    y_true_granular = []
    
    for imgs, labels in dataset:
        p = model.predict(imgs, verbose=0)
        binary_preds.append(p[0])
        granular_preds.append(p[1])
        y_true_granular.append(np.argmax(labels['granular_output'], axis=1))
        
    return np.concatenate(binary_preds), np.concatenate(granular_preds), np.concatenate(y_true_granular)

_, gran_prob_mob, y_test_true = get_predictions(model_mobilenet, test_ds)
_, gran_prob_res, _ = get_predictions(model_resnet, test_ds)

ensemble_prob = (gran_prob_mob + gran_prob_res) / 2.0
y_pred_ensemble = np.argmax(ensemble_prob, axis=1)

acc_ens = np.mean(y_pred_ensemble == y_test_true)
print(f"Ensemble Accuracy: {acc_ens:.4f}")

# Classification Report
present_labels = np.unique(y_test_true)
present_class_names = [le.classes_[i] for i in present_labels]

print(classification_report(y_test_true, y_pred_ensemble, labels=present_labels, target_names=present_class_names))

# Confusion Matrix
cm = confusion_matrix(y_test_true, y_pred_ensemble, labels=present_labels)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=present_class_names, yticklabels=present_class_names, cmap='Blues')
plt.title(f"Ensemble Confusion Matrix (Acc: {acc_ens:.2f})")
plt.show()

# Grad-CAM (fixed for new loading)
def make_gradcam_heatmap(img_tensor, model, last_conv_layer_name):
    grad_model = Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.get_layer('granular_output').output]
    )
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_tensor)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Get one batch for visualization
for imgs, labels in test_ds.take(1):
    img = imgs[0]
    true_idx = np.argmax(labels['granular_output'][0])
    
    # We need to traverse down MobileNetV2 to find the Conv layer.
    # In Keras applications, layers are often named nicely.
    # For MobileNetV2, 'Conv_1' is the top conv layer.
    try:
        heatmap = make_gradcam_heatmap(tf.expand_dims(img, 0), model_mobilenet, 'Conv_1')
        
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1)
        plt.imshow(img)
        plt.title(f"True: {le.classes_[true_idx]}")
        plt.axis('off')
        
        plt.subplot(1,2,2)
        plt.imshow(img)
        plt.imshow(cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE)), alpha=0.5, cmap='jet')
        plt.title("Grad-CAM")
        plt.axis('off')
        plt.show()
    except Exception as e:
        print(f"Grad-CAM visualization skipped: {e}")
        
    break

# Save
model_mobilenet.save("task1_mobilenet_hierarchical.h5")
print("Model saved.")
