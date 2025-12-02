import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import time

# =========================================================
# CONFIGURACIÓN Y CARGA DEL MODELO LSTM
# =========================================================

# Rutas de los archivos generados en el entrenamiento
MODEL_PATH = 'sign_language_model.h5'
CLASSES_PATH = 'label_classes.npy'

# Variables del modelo
SEQUENCE_LENGTH = 30  # Debe coincidir con MAX_SEQUENCE_LENGTH usado para grabar
# AJUSTADO: Se ha reducido el umbral de confianza a 0.50 (50%) para un reconocimiento más rápido.
LSTM_CONFIDENCE_THRESHOLD = 0.50 
REPOSO_LABEL = "REPOSO" # Asegúrate de que esta etiqueta coincida con la que usaste al grabar
# NOTA: Ahora, cuando el modelo detecte 'REPOSO' con alta confianza, se añadirá un ESPACIO.

try:
    # 1. Cargar el modelo LSTM
    model = load_model(MODEL_PATH)
    
    # 2. Cargar las clases (etiquetas: ['ADIOS', 'HOLA', 'REPOSO', ...])
    label_classes = np.load(CLASSES_PATH)
    NUM_CLASSES = len(label_classes)
    
    print(f"\n[INFO] Modelo cargado exitosamente: {MODEL_PATH}")
    print(f"[INFO] Clases cargadas: {label_classes}")
    
except FileNotFoundError:
    print(f"\n[ERROR FATAL] Archivos de modelo/clases no encontrados.")
    print(f"Asegúrate de que '{MODEL_PATH}' y '{CLASSES_PATH}' existan y estén en el mismo directorio.")
    exit()
except Exception as e:
    print(f"\n[ERROR FATAL] No se pudo cargar el modelo o las clases: {e}")
    exit()

# Configuración de MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=1)

# Variables de estado para la predicción en tiempo real
sequence_buffer = [] # Almacena los últimos 30 frames
current_prediction = "Esperando..."
prediction_confidence = 0.0

# Variables de estado para el Teclado y la Acumulación de Texto
typed_text = ""
last_action_time = time.time()
# AJUSTADO: Aumentado el tiempo de espera a 2.0 segundos para una mayor estabilidad en el reconocimiento de señas.
ACTION_COOLDOWN = 2.0 

# Colores para la Estética
COLOR_BACKGROUND = (245, 245, 245) # Gris claro
COLOR_TEXT = (20, 20, 20)          # Negro
COLOR_PREDICTION = (0, 150, 0)     # Verde oscuro
COLOR_CONFIDENCE_LOW = (0, 0, 255) # Rojo
COLOR_CONFIDENCE_HIGH = (0, 128, 0) # Verde

# =========================================================
# FUNCIONES AUXILIARES (LSTM)
# =========================================================

def extract_landmarks(hand_landmarks):
    """Extrae y normaliza las 63 coordenadas (X, Y, Z) de la mano."""
    data = []
    for landmark in hand_landmarks.landmark:
        data.extend([landmark.x, landmark.y, landmark.z])
    return np.array(data, dtype=np.float32)

def predict_sequence(sequence):
    """Realiza la predicción usando el modelo LSTM."""
    input_sequence = np.expand_dims(sequence, axis=0) 
    predictions = model.predict(input_sequence, verbose=0)[0]
    predicted_index = np.argmax(predictions)
    predicted_label = label_classes[predicted_index]
    confidence = predictions[predicted_index]
    
    return predicted_label, confidence

# =========================================================
# NOTA: Las funciones auxiliares de dactilología para el ESPACIO (puño cerrado) 
# han sido eliminadas ya que ahora el ESPACIO se asigna a la seña 'REPOSO'.
# =========================================================


# =========================================================
# BUCLE PRINCIPAL DE RECONOCIMIENTO
# =========================================================

cap = cv2.VideoCapture(0)

print(f"\n--- Reconocimiento de LSE en Tiempo Real Iniciado ---")
print(f"El modelo LSTM reconoce: {label_classes}")
print(f"El sistema utiliza la seña de REPOSO para insertar un ESPACIO.")
print(f"Presiona 'P' para EXPORTAR texto. Presiona 'R' para BORRAR texto. Presiona 'ESC' para salir.")


while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1) # Voltear la imagen
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_image)
    
    hand_detected = False

    if results.multi_hand_landmarks:
        # Puesto que max_num_hands=1, solo procesaremos la única mano detectada, sea izquierda o derecha.
        for hand_landmarks in results.multi_hand_landmarks:
            hand_detected = True
                
            # Dibujar los landmarks de la mano
            mp_drawing.draw_landmarks(
                image, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(135, 206, 250), thickness=2, circle_radius=4), # Azul claro
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2) # Rojo
            )

            # Extraer datos para el flujo LSTM
            frame_data = extract_landmarks(hand_landmarks)
            
            # --- Flujo 1: LSTM (Palabras, Letras y Reposo/Espacio) ---
            sequence_buffer.append(frame_data)
            
            if len(sequence_buffer) > SEQUENCE_LENGTH:
                sequence_buffer.pop(0) 

            break # Salir después de procesar la única mano

    # ----------------------------------------------------
    # LÓGICA DE PREDICCIÓN Y ACUMULACIÓN DE TEXTO
    # ----------------------------------------------------
    
    current_time = time.time()
    action_to_add = None 
    
    # 1. Intento de predicción LSTM (Palabras, Letras y ESPACIO)
    if hand_detected and len(sequence_buffer) == SEQUENCE_LENGTH:
        
        predicted_label, confidence = predict_sequence(np.array(sequence_buffer))
        
        current_prediction = predicted_label
        prediction_confidence = confidence

        # Si la confianza es alta Y el cooldown ha pasado, intentar añadir el texto
        if confidence > LSTM_CONFIDENCE_THRESHOLD and (current_time - last_action_time >= ACTION_COOLDOWN):
            
            if predicted_label == REPOSO_LABEL:
                # *** CAMBIO CLAVE: REPOSO ahora significa ESPACIO ***
                action_to_add = " "
                current_prediction = "[ESPACIO: REPOSO]" # Feedback visual
            else:
                # Cualquier otra etiqueta es la seña real
                action_to_add = predicted_label

    # 2. ACUMULACIÓN: Añadir la acción al texto
    if action_to_add:
        typed_text += action_to_add
        last_action_time = current_time 

    # ----------------------------------------------------
    # VISUALIZACIÓN EN PANTALLA (ESTÉTICA MEJORADA)
    # ----------------------------------------------------
    
    height, width, _ = image.shape
    
    # 1. Caja de Texto Acumulado (Parte Superior)
    cv2.rectangle(image, (0, 0), (width, 80), COLOR_BACKGROUND, -1)
    cv2.line(image, (0, 80), (width, 80), COLOR_TEXT, 2)
    
    cv2.putText(image, "TEXTO RECONOCIDO:", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1, cv2.LINE_AA)
    
    # Limitar el texto mostrado a las últimas 60 caracteres
    display_text = typed_text[-60:]
    cv2.putText(image, display_text, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_PREDICTION, 2, cv2.LINE_AA)

    # 2. Caja de Predicción Actual (Parte Inferior)
    cv2.rectangle(image, (0, height - 90), (width, height), COLOR_BACKGROUND, -1)
    cv2.line(image, (0, height - 90), (width, height - 90), COLOR_TEXT, 2)
    
    # Texto de Predicción Actual
    pred_text = f"PREDICCIÓN: {current_prediction}"
    # Si la predicción es REPOSO/ESPACIO, usamos un color de fondo diferente para el texto
    text_color = COLOR_TEXT if current_prediction not in (REPOSO_LABEL, "[ESPACIO: REPOSO]") else (100, 100, 100) # Gris para Reposo/Espacio
    cv2.putText(image, pred_text, (10, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2, cv2.LINE_AA)
    
    # Confianza
    confidence_text = f"CONFIANZA: {prediction_confidence*100:.1f}%"
    conf_color = COLOR_CONFIDENCE_HIGH if prediction_confidence >= LSTM_CONFIDENCE_THRESHOLD else COLOR_CONFIDENCE_LOW
    cv2.putText(image, confidence_text, (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, conf_color, 2, cv2.LINE_AA)
    
    # Estado del Buffer
    buffer_status = f"Buffer: {len(sequence_buffer)}/{SEQUENCE_LENGTH}"
    cv2.putText(image, buffer_status, (width - 150, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)


    cv2.imshow("Reconocedor Híbrido de LSE", image)

    # Manejo de teclas (ESC, P, R)
    key = cv2.waitKey(1) & 0xFF
    
    if key == 27: # ESC para salir
        break
    
    if key == ord('r') or key == ord('R'): # R para borrar texto
        typed_text = ""
        print("[ACCIÓN] Texto acumulado borrado.")

    if key == ord('p') or key == ord('P'): # P para exportar a TXT
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"texto_reconocido_{timestamp}.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(typed_text)
        print(f"[ACCIÓN] Texto exportado a: {filename}")


# Limpieza al cerrar la cámara
cap.release()
cv2.destroyAllWindows()
s