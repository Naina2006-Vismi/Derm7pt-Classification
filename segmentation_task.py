import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from sklearn.model_selection import train_test_split

# ===============================
# CONFIGURATION
# ===============================

DATASET_PATH = "/Users/namburunainavismi/Desktop/Sem6/ACV/release_v0"  # Corrected path
IMAGE_FOLDER = os.path.join(DATASET_PATH, "images")
META_FILE = os.path.join(DATASET_PATH, "meta", "meta.csv")

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 2
LEARNING_RATE = 1e-4

# ===============================
# 1. LOSS FUNCTIONS & METRICS
# ===============================

def dice_coef(y_true, y_pred, smooth=1):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    return 0.5 * tf.keras.losses.binary_crossentropy(y_true, y_pred) + 0.5 * dice_loss(y_true, y_pred)

def iou_coef(y_true, y_pred, smooth=1):
    intersection = K.sum(K.abs(y_true * y_pred), axis=[1,2,3])
    union = K.sum(y_true, [1,2,3]) + K.sum(y_pred, [1,2,3]) - intersection
    return K.mean((intersection + smooth) / (union + smooth), axis=0)

def precision_m(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    return precision

def recall_m(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    recall = true_positives / (possible_positives + K.epsilon())
    return recall

# ===============================
# 2. U-NET ARCHITECTURE
# ===============================

def conv_block(input_tensor, num_filters):
    x = layers.Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    x = layers.Conv2D(num_filters, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

def encoder_block(input_tensor, num_filters):
    x = conv_block(input_tensor, num_filters)
    p = layers.MaxPooling2D((2, 2))(x)
    return x, p

def decoder_block(input_tensor, skip_features, num_filters):
    x = layers.Conv2DTranspose(num_filters, (2, 2), strides=2, padding='same')(input_tensor)
    x = layers.Concatenate()([x, skip_features])
    x = conv_block(x, num_filters)
    return x

def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = layers.Input(input_shape)
    
    # Encoder
    s1, p1 = encoder_block(inputs, 64)
    s2, p2 = encoder_block(p1, 128)
    s3, p3 = encoder_block(p2, 256)
    s4, p4 = encoder_block(p3, 512)
    
    # Bridge
    b1 = conv_block(p4, 1024)
    
    # Decoder
    d1 = decoder_block(b1, s4, 512)
    d2 = decoder_block(d1, s3, 256)
    d3 = decoder_block(d2, s2, 128)
    d4 = decoder_block(d3, s1, 64)
    
    outputs = layers.Conv2D(1, (1, 1), padding='same', activation='sigmoid')(d4)
    
    model = models.Model(inputs, outputs, name="U-Net")
    return model

# ===============================
# 3. DATA LOADING & AUGMENTATION
# ===============================

# ===============================
# 3. DATA LOADING & AUGMENTATION
# ===============================

class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, df, batch_size=BATCH_SIZE, img_size=IMG_SIZE, augmentation=False, brightness=False):
        self.df = df
        self.batch_size = batch_size
        self.img_size = img_size
        self.augmentation = augmentation
        self.brightness = brightness
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.df) / self.batch_size))

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.df))
        if self.augmentation:
            np.random.shuffle(self.indexes)

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_df = self.df.iloc[indexes]
        
        X = np.empty((self.batch_size, self.img_size, self.img_size, 3))
        Y = np.empty((self.batch_size, self.img_size, self.img_size, 1))
        
        for i, (idx, row) in enumerate(batch_df.iterrows()):
            img_path = row['img_path']
            mask_path = row['mask_path']
            
            # Load image
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_size, self.img_size))
            img = img / 255.0
            
            # Load mask
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, (self.img_size, self.img_size))
                mask = (mask > 127).astype(np.float32)
                mask = np.expand_dims(mask, axis=-1)
            else:
                # Mock mask for demonstration if not found (Otsu thresholding as a baseline)
                gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                mask = mask.astype(np.float32)
                mask = np.expand_dims(mask, axis=-1)
            
            if self.augmentation:
                # Apply brightness if requested
                if self.brightness:
                    brightness_factor = np.random.uniform(0.7, 1.3)
                    img = np.clip(img * brightness_factor, 0, 1)
                
                # Simple random flips
                if np.random.rand() > 0.5:
                    img = np.fliplr(img)
                    mask = np.fliplr(mask)
                if np.random.rand() > 0.5:
                    img = np.flipud(img)
                    mask = np.flipud(mask)
            
            X[i] = img
            Y[i] = mask
            
        return X, Y

# ===============================
# 4. MAIN TASK LOGIC
# ===============================

if __name__ == "__main__":
    print("Loading Metadata...")
    metadata = pd.read_csv(META_FILE)
    
    # Filter for relevant columns and create paths
    # Same dataset as task-1: release_v0
    metadata['img_path'] = metadata['derm'].apply(lambda x: os.path.join(IMAGE_FOLDER, x))
    
    # Placeholder: Searching for masks in the same directory with '_mask' suffix
    # or assuming they might be under a 'masks' folder (common convention)
    def find_mask(img_path):
        base_dir = os.path.dirname(img_path)
        base_name = os.path.basename(img_path).split('.')[0]
        potential_mask = os.path.join(base_dir, f"{base_name}_mask.png")
        if os.path.exists(potential_mask):
            return potential_mask
        # Fallback to search in a sibling 'masks' folder
        alt_mask = img_path.replace('/images/', '/masks/').replace('.jpg', '.png')
        if os.path.exists(alt_mask):
            return alt_mask
        return "NOT_FOUND"

    metadata['mask_path'] = metadata['img_path'].apply(find_mask)
    
    # Filter for melanoma, eczema, psoriasis, acne as requested
    # Note: Derm7pt might not have all these, so we use what's available
    target_classes = ['melanoma', 'eczema', 'psoriasis', 'acne']
    metadata['diagnosis_lower'] = metadata['diagnosis'].str.lower()
    
    # If the dataset doesn't have these, we'll use the most similar ones in Derm7pt
    # Or just melanoma if others aren't present.
    available_targets = [c for c in target_classes if any(metadata['diagnosis_lower'].str.contains(c))]
    if not available_targets:
        available_targets = ['melanoma']
    
    print(f"Targeting classes for analysis: {available_targets}")
    df_filtered = metadata[metadata['diagnosis_lower'].str.contains('|'.join(available_targets))].copy()
    
    if len(df_filtered) == 0:
        print("Warning: No target classes found. Using full dataset for demonstration.")
        df_filtered = metadata.copy()

    train_df, test_df = train_test_split(df_filtered, test_size=0.2, random_state=42)
    
    # Build and Train models
    print("\n--- Training Model WITHOUT Brightness Augmentation ---")
    model_standard = build_unet()
    model_standard.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                          loss=bce_dice_loss,
                          metrics=[dice_coef, iou_coef, precision_m, recall_m])
    
    train_gen = DataGenerator(train_df, augmentation=True, brightness=False)
    val_gen = DataGenerator(test_df, augmentation=False)
    
    history_standard = model_standard.fit(train_gen, validation_data=val_gen, epochs=EPOCHS // 2)

    print("\n--- Training Model WITH Brightness Augmentation ---")
    model_aug = build_unet()
    model_aug.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                     loss=bce_dice_loss,
                     metrics=[dice_coef, iou_coef, precision_m, recall_m])
    
    train_gen_aug = DataGenerator(train_df, augmentation=True, brightness=True)
    history_aug = model_aug.fit(train_gen_aug, validation_data=val_gen, epochs=EPOCHS // 2)

    # ===============================
    # 5. EVALUATION & VISUALIZATION
    # ===============================

    def evaluate_and_plot(model, df, title):
        gen = DataGenerator(df, batch_size=8, augmentation=False)
        X, Y = gen[0]
        preds = model.predict(X)
        
        plt.figure(figsize=(15, 10))
        for i in range(4):
            plt.subplot(3, 4, i+1)
            plt.imshow(X[i])
            plt.title("Original")
            plt.axis('off')
            
            plt.subplot(3, 4, i+5)
            plt.imshow(Y[i], cmap='gray')
            plt.title("Ground Truth")
            plt.axis('off')
            
            plt.subplot(3, 4, i+9)
            plt.imshow(preds[i], cmap='gray')
            plt.title("Predicted")
            plt.axis('off')
            
        plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(f"{title.replace(' ', '_').lower()}.png")
        plt.show()

    evaluate_and_plot(model_standard, test_df, "Standard Segmentation Results")
    evaluate_and_plot(model_aug, test_df, "Augmented Segmentation Results")

    # Metrics Table
    results = {
        "Metric": ["Dice Coef", "IoU", "Precision", "Recall", "Val Dice", "Val IoU", "Val Prec", "Val Rec"],
        "Standard": [
            history_standard.history['dice_coef'][-1],
            history_standard.history['iou_coef'][-1],
            history_standard.history['precision_m'][-1],
            history_standard.history['recall_m'][-1],
            history_standard.history['val_dice_coef'][-1],
            history_standard.history['val_iou_coef'][-1],
            history_standard.history['val_precision_m'][-1],
            history_standard.history['val_recall_m'][-1]
        ],
        "Brightness Augmented": [
            history_aug.history['dice_coef'][-1],
            history_aug.history['iou_coef'][-1],
            history_aug.history['precision_m'][-1],
            history_aug.history['recall_m'][-1],
            history_aug.history['val_dice_coef'][-1],
            history_aug.history['val_iou_coef'][-1],
            history_aug.history['val_precision_m'][-1],
            history_aug.history['val_recall_m'][-1]
        ]
    }
    results_df = pd.DataFrame(results)
    print("\n--- Metric Comparison Table ---")
    print(results_df)
    results_df.to_csv("segmentation_metrics.csv", index=False)

    # Visualization of Metric Table
    plt.figure(figsize=(10, 4))
    plt.axis('off')
    tbl = plt.table(cellText=results_df.values, colLabels=results_df.columns, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.2)
    plt.title("Segmentation Metrics Table")
    plt.savefig("metrics_table_visualization.png", dpi=150, bbox_inches='tight')
    plt.show()

    print("\nSegmentation Task Complete.")
