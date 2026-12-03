import os
from flask import Flask, request, render_template, jsonify
from PIL import Image
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Initialize Flask app
app = Flask(__name__)

# Define class names (replace with your actual class names)
tr_class_names = ['Alavade',
 'Aluva',
 'Bada_Irugu',
 'Cutlet',
 'Haalpiti_aluwa',
 'Itli',
 'Kavum',
 'Kiri appa',
 'Kiribath',
 'Kithul_thalapa',
 'Konda_kewum',
 'Levariya',
 'Mun_kewunm',
 'Munguli',
 'Panivalalu',
 'Pittu',
 'Roll',
 'Roti',
 'Thala_aggala',
 'Unduvade',
 'Valithalapa',
 'Wandu']  # Training class names
ts_class_names = tr_class_names  # Assuming test class names are the same

def predict(img):
    # Convert image to RGB (remove alpha channel if present)
    img = img.convert("RGB")  # Ensures the image has 3 channels

    # Convert PIL image to NumPy array
    img_array = np.array(img)

    # Convert to tensor format expected by the model
    img_array = tf.keras.preprocessing.image.img_to_array(img_array)
    img_array = tf.image.resize(img_array, (100, 100))  # Resize if needed
    img_array = tf.expand_dims(img_array, 0)  # Add batch dimension

    # Load the trained model
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "new_final_model.h5")  # Adjust path to your saved model
    model = tf.keras.models.load_model(model_path)

    # Make prediction
    predictions = model.predict(img_array)

    predicted_class = ts_class_names[np.argmax(predictions[0])]
    confidence = round(100 * np.max(predictions[0]), 2)
    return predicted_class, confidence

# Route for the home page
@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        # Check if a file is uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if file:
            # Read the uploaded image
            try:
                image = Image.open(file.stream)
                # Preprocess the image
                
                # Make prediction
                predicted_class, confidence = predict(image)
                
                # Optional: Generate and save the image for display
                plt.figure(figsize=(3, 3))
                plt.imshow(np.squeeze(image) * 255.0)  # Denormalize for display
                plt.title(f"Predicted: {predicted_class} ({confidence:.2f}%)")
                plt.axis('off')
                plt.savefig('static/predicted_image.png')
                plt.close()
                
                return render_template('result.html', 
                                      predicted_class=predicted_class, 
                                      confidence=confidence,
                                      image_path='predicted_image.png')
            except Exception as e:
                return jsonify({'error': str(e)}), 500
    
    return render_template('upload.html')

if __name__ == '__main__':
    # Create static folder if it doesn't exist
    if not os.path.exists('static'):
        os.makedirs('static')
    
    app.run(debug=True, host='0.0.0.0', port=5000)