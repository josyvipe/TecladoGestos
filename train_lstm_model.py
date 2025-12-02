import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os
import glob
import random

print("--- Iniciando Script de Entrenamiento LSTM para LSE ---")

# 1. Definir la ruta donde se buscarán los archivos de datos (.npy)
# Asume que los archivos .npy están en el mismo directorio que este script.
DATA_PATH = '.'

# 2. Cargar los Archivos de Datos (X_data y y_labels)
# Buscamos todos los archivos X_data y y_labels generados por el grabador
x_files = glob.glob(os.path.join(DATA_PATH, 'X_data_*.npy'))
y_files = glob.glob(os.path.join(DATA_PATH, 'y_labels_*.npy'))

if not x_files or not y_files:
    print("\n[ERROR] No se encontraron archivos .npy para entrenamiento.")
    print("Asegúrate de haber presionado 's' en el script 'virtualhandkey_recorder.py' y que los archivos estén en este directorio.")
    exit()

# Cargar y concatenar todos los datos X (las secuencias de coordenadas)
X_data_list = [np.load(f) for f in x_files]
X = np.concatenate(X_data_list, axis=0)

# Cargar y concatenar todas las etiquetas Y
Y_labels_list = [np.load(f).tolist() for f in y_files]
# Asegurar que las etiquetas se aplanen si están en listas anidadas
Y_flat = [label for sublist in Y_labels_list for label in sublist]
Y = np.array(Y_flat)

print(f"\nDatos X cargados (Secuencias): {X.shape}") 
print(f"Datos Y cargados (Etiquetas): {Y.shape}") 
print(f"Clases únicas encontradas: {np.unique(Y)}")

# 3. Preprocesamiento de Etiquetas (Codificación)
# Convertir las etiquetas de texto (e.g., "HOLA", "ADIOS") a números y luego a one-hot encoding
le = LabelEncoder()
Y_encoded = le.fit_transform(Y) # Convierte "HOLA" -> 0, "ADIOS" -> 1
Y_categorical = to_categorical(Y_encoded) # Convierte 0 -> [1, 0], 1 -> [0, 1]

# Obtener el número de clases (ej: 2 si solo grabamos HOLA y ADIOS)
NUM_CLASSES = Y_categorical.shape[1]
# Obtener las dimensiones de entrada para el modelo
N_SEQUENCES = X.shape[0] # Número total de secuencias
N_STEPS = X.shape[1] # Longitud de la secuencia (ej: 30 frames)
N_FEATURES = X.shape[2] # Número de coordenadas por frame (63)

print(f"Número de Clases (Salidas): {NUM_CLASSES}")
print(f"Forma de entrada del modelo (LSTM input shape): ({N_STEPS}, {N_FEATURES})")

# 4. Dividir los datos en conjuntos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, Y_categorical, test_size=0.20, random_state=random.randint(1, 100)
)
print(f"Conjunto de Entrenamiento (X_train): {X_train.shape}")
print(f"Conjunto de Prueba (X_test): {X_test.shape}")


# 5. Construcción del Modelo LSTM
model = Sequential()
# Primera capa LSTM: Procesará la secuencia de frames
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(N_STEPS, N_FEATURES)))
# Segunda capa LSTM: Procesa la salida de la primera
model.add(LSTM(128, return_sequences=False, activation='relu'))
# Capa Densa (Fully Connected)
model.add(Dense(64, activation='relu'))
# Capa de Salida: Tantas neuronas como clases tengamos (ej: 2)
model.add(Dense(NUM_CLASSES, activation='softmax'))

# Compilar el modelo
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("\n--- Resumen del Modelo ---")
model.summary()

# 6. Entrenamiento del Modelo
print("\n--- Entrenando el Modelo (Esto tardará unos minutos) ---")
# Usamos un callback para detener el entrenamiento si la precisión no mejora
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10)

model.fit(
    X_train, 
    y_train, 
    epochs=100, # Número máximo de épocas
    batch_size=32, 
    validation_data=(X_test, y_test),
    callbacks=[early_stopping]
)

# 7. Evaluación y Guardado
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n[EVALUACIÓN FINAL] Pérdida (Loss): {loss:.4f}, Precisión (Accuracy): {acc:.4f}")

# Guardar el modelo entrenado y el codificador de etiquetas
MODEL_NAME = 'sign_language_model.h5'
model.save(MODEL_NAME)
print(f"\n[GUARDADO] Modelo LSTM guardado como: {MODEL_NAME}")

# Guardar las clases para la predicción en tiempo real
np.save('label_classes.npy', le.classes_)
print(f"[GUARDADO] Clases de etiquetas guardadas como: label_classes.npy")

print("\n--- ENTRENAMIENTO COMPLETADO. Puedes pasar al Paso 4. ---")