from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

app = Flask(__name__)
CORS(app)

# Load the trained model
model = tf.keras.models.load_model('new_rnn_model.h5')

# Load data and prepare scaler
data = pd.read_csv('FloodPrediction.csv')
feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(data[feature_names])  # Fit the scaler on the training data features

@app.route('/predict', methods=['POST'])
def predict():
    try:
        req_data = request.get_json()
        
        # Extract features from the request
        features = [req_data[feature] for feature in feature_names]

        # Scale the input features
        scaled_inputs = scaler.transform([features])
        
        # Reshape input for the RNN model (batch_size=1, timesteps=1, features=n_features)
        X_rnn_input = scaled_inputs.reshape(1, 1, len(feature_names))
        
        # Predict flood
        prediction = model.predict(X_rnn_input).flatten()
        binary_prediction = int(prediction > 0.5)

        # Return prediction result
        return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})
    
    except KeyError as e:
        return jsonify({'error': f'Missing key: {e.args[0]}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)


# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.preprocessing import MinMaxScaler

# app = Flask(__name__)
# CORS(app)

# # Load the trained model
# model = tf.keras.models.load_model('new_rnn_model.h5')

# # Load data for scaling
# data = pd.read_csv('FloodPrediction.csv')
# feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# # Function to scale input features
# def scale_features(features, data):
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     data_features = data[feature_names].copy()  # Only use the features defined in feature_names
#     scaler.fit(data_features)
#     scaled_features = scaler.transform([features])
#     return scaled_features

# @app.route('/predict', methods=['POST'])
# def predict():
#     req_data = request.get_json()
#     features = [req_data[feature] for feature in feature_names]
    
#     # Scale the input features
#     scaled_inputs = scale_features(features, data)
#     print(f"Scaled inputs: {scaled_inputs}")  # Debugging: print scaled inputs
#     X_rnn_input = scaled_inputs.reshape(1, 1, -1)
    
#     # Predict flood
#     prediction = model.predict(X_rnn_input).flatten()
#     print(f"Raw prediction: {prediction}")  # Debugging: print raw prediction
#     binary_prediction = int(prediction > 0.5)
    
#     return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})

# if __name__ == '__main__':
#     app.run(debug=True)


# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.preprocessing import MinMaxScaler

# app = Flask(__name__)
# CORS(app)

# # ✅ Load the model properly
# from sklearn.neighbors import KNeighborsClassifier
# import pickle

# model = KNeighborsClassifier(n_neighbors=5)
# # Train your model...
# pickle.dump(model, open("KNN.pkl", "wb"))  # Save as .pkl
# with open("KNN.pkl", "rb") as f:
#     model = pickle.load(f)


# #
# #  try:
# #     model = tf.keras.models.load_model("KNN.h5")  # Load TensorFlow model
# #     print("✅ Model loaded successfully!")
# # except Exception as e:
# #     print(f"❌ Failed to load model: {e}")
# #     model = None

# # Load dataset
# data = pd.read_csv("kerala.csv")
# feature_names = ["Year", "Month", "Rainfall", "Relative_Humidity", "Wind_Speed", "Cloud_Coverage"]

# def scale_features(features, data):
#     """Scale input features using MinMaxScaler."""
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     data_features = data[feature_names].copy()
#     scaler.fit(data_features)
#     scaled_features = scaler.transform([features])
#     return scaled_features

# @app.route("/predict", methods=["POST"])
# def predict():
#     if model is None:
#         return jsonify({"error": "Model failed to load"}), 500
    
#     req_data = request.get_json()

#     if not all(feature in req_data for feature in feature_names):
#         return jsonify({"error": "Missing required input features"}), 400

#     features = [req_data[feature] for feature in feature_names]
#     scaled_inputs = scale_features(features, data)
    
#     # ✅ TensorFlow models expect input shape (batch_size, time_steps, features)
#     X_input = scaled_inputs.reshape(1, 1, -1)
#     prediction = model.predict(X_input).flatten()

#     binary_prediction = int(prediction > 0.5)

#     return jsonify({"prediction": "Flood" if binary_prediction else "No Flood"})

# @app.route("/health", methods=["GET"])
# def health_check():
#     return jsonify({"status": "API is running", "model_loaded": model is not None})

# if __name__ == "__main__":
#     app.run(debug=True)



# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.preprocessing import MinMaxScaler

# app = Flask(__name__)
# CORS(app)

# import pickle

# with open('KNN.h5', 'rb') as f:  # Rename it to KNN.pkl if possible
#     model = pickle.load(f)

# # # Load the trained RNN model
# # model = tf.keras.models.load_model('KNN.h5')

# # Load dataset
# data = pd.read_csv('kerala.csv')
# feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# def scale_features(features, data):
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     data_features = data[feature_names].copy()
#     scaler.fit(data_features)
#     scaled_features = scaler.transform([features])
#     return scaled_features

# @app.route('/predict', methods=['POST'])
# def predict():
#     req_data = request.get_json()
#     features = [req_data[feature] for feature in feature_names]
    
#     scaled_inputs = scale_features(features, data)
#     print(f"Scaled inputs: {scaled_inputs}")   
#     X_rnn_input = scaled_inputs.reshape(1, 1, -1)
   
#     prediction = model.predict(X_rnn_input).flatten()
#     print(f"Raw prediction: {prediction}")  
#     binary_prediction = int(prediction > 0.5)
    
#     return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})

# @app.route('/health', methods=['GET'])
# def health_check():
#     return jsonify({"status": "API is running"})

# if __name__ == '__main__':
#     app.run(debug=True)

# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.preprocessing import MinMaxScaler

# app = Flask(__name__)
# CORS(app)

# # Load the trained model
# model = tf.keras.models.load_model('new_rnn_model.h5')

# # Load data for scaling
# data = pd.read_csv('FloodPrediction.csv')
# feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# # Function to scale input features
# def scale_features(features, data):
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     data_features = data[feature_names].copy()  # Only use the features defined in feature_names
#     scaler.fit(data_features)
#     scaled_features = scaler.transform([features])
#     return scaled_features

# @app.route('/predict', methods=['POST'])
# def predict():
#     req_data = request.get_json()
#     features = [req_data[feature] for feature in feature_names]
    
#     # Scale the input features
#     scaled_inputs = scale_features(features, data)
#     print(f"Scaled inputs: {scaled_inputs}")  # Debugging: print scaled inputs
#     X_rnn_input = scaled_inputs.reshape(1, 1, -1)
    
#     # Predict flood
#     prediction = model.predict(X_rnn_input).flatten()
#     print(f"Raw prediction: {prediction}")  # Debugging: print raw prediction
#     binary_prediction = int(prediction > 0.5)
    
#     return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})

# if __name__ == '__main__':
#     app.run(debug=True)
#yomo loco
# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.preprocessing import MinMaxScaler

# app = Flask(__name__)
# CORS(app)


# model = tf.keras.models.load_model('new_rnn_model.h5')


# data = pd.read_csv('FloodPrediction.csv')
# feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# def scale_features(features, data):
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     data_features = data[feature_names].copy() 
#     scaler.fit(data_features)
#     scaled_features = scaler.transform([features])
#     return scaled_features

# @app.route('/predict', methods=['POST'])
# def predict():
#     req_data = request.get_json()
#     features = [req_data[feature] for feature in feature_names]
    
    
#     scaled_inputs = scale_features(features, data)
#     print(f"Scaled inputs: {scaled_inputs}")   
#     X_rnn_input = scaled_inputs.reshape(1, 1, -1)
   
#     prediction = model.predict(X_rnn_input).flatten()
#     print(f"Raw prediction: {prediction}")  
#     binary_prediction = int(prediction > 0.5)
    
#     return jsonify({'prediction': 'No Flood' if binary_prediction else 'Flood'})

# if __name__ == '__main__':
#     app.run(debug=True)



# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# import joblib  # Import for loading the scaler

# app = Flask(__name__)
# CORS(app)

# # Load the pre-trained model
# model = tf.keras.models.load_model('rnn_model.h5')

# # Load the saved scaler
# scaler = joblib.load('scaler.pkl')  # Ensure the file is in the same directory

# # Define the feature names
# feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# @app.route('/predict', methods=['POST'])
# def predict():
#     req_data = request.get_json()
#     features = [req_data[feature] for feature in feature_names]
    
#     # Scale the input features
#     scaled_inputs = scaler.transform([features])
#     print(f"Scaled inputs: {scaled_inputs}")   
#     X_rnn_input = scaled_inputs.reshape(1, 1, -1)
   
#     # Make the prediction
#     prediction = model.predict(X_rnn_input).flatten()
#     print(f"Raw prediction: {prediction}")  
#     binary_prediction = int(prediction > 0.5)
    
#     return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})

# if __name__ == '__main__':
#     app.run(debug=True)



# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import joblib
# import pandas as pd
# import tensorflow as tf

# app = Flask(__name__)
# CORS(app)

# # Load the pre-trained model and scaler
# model = tf.keras.models.load_model('rnn_model.h5')
# scaler = joblib.load('/home/husnain/StudioProjects/Fyp_project (2)/Fyp_project/Fyp_code/final/scaler.pkl')

# # Define the feature columns
# feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# @app.route('/predict', methods=['POST'])
# def predict():
#     req_data = request.get_json()
#     features = [req_data[feature] for feature in feature_names]

#     # Scale the features
#     scaled_features = scaler.transform([features])

#     # Reshape for RNN input
#     X_rnn_input = scaled_features.reshape(1, 1, -1)

#     # Get prediction
#     prediction = model.predict(X_rnn_input).flatten()
#     binary_prediction = int(prediction > 0.5)

#     return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})

# if __name__ == '__main__':
#     app.run(debug=True)



# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.preprocessing import MinMaxScaler

# app = Flask(__name__)
# CORS(app)


# model = tf.keras.models.load_model('rnn_model.h5')


# data = pd.read_csv('FloodPrediction.csv')
# feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# def scale_features(features, data):
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     data_features = data[feature_names].copy() 
#     scaler.fit(data_features)
#     scaled_features = scaler.transform([features])
#     return scaled_features

# @app.route('/predict', methods=['POST'])
# def predict():
#     req_data = request.get_json()
#     features = [req_data[feature] for feature in feature_names]
    
    
#     scaled_inputs = scale_features(features, data)
#     print(f"Scaled inputs: {scaled_inputs}")   
#     X_rnn_input = scaled_inputs.reshape(1, 1, -1)
   
#     prediction = model.predict(X_rnn_input).flatten()
#     print(f"Raw prediction: {prediction}")  
#     binary_prediction = int(prediction > 0.5)
    
#     return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})

# if __name__ == '__main__':
#     app.run(debug=True)
# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.preprocessing import MinMaxScaler

# app = Flask(__name__)
# CORS(app)


# model = tf.keras.models.load_model('new_rnn_model.h5')


# data = pd.read_csv('FloodPrediction.csv')
# feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# def scale_features(features, data):
#     scaler = MinMaxScaler(feature_range=(0, 1))
#     data_features = data[feature_names].copy() 
#     scaler.fit(data_features)
#     scaled_features = scaler.transform([features])
#     return scaled_features

# @app.route('/predict', methods=['POST'])
# def predict():
#     req_data = request.get_json()
#     features = [req_data[feature] for feature in feature_names]
    
    
#     scaled_inputs = scale_features(features, data)
#     print(f"Scaled inputs: {scaled_inputs}")   
#     X_rnn_input = scaled_inputs.reshape(1, 1, -1)
   
#     prediction = model.predict(X_rnn_input).flatten()
#     print(f"Raw prediction: {prediction}")  
#     binary_prediction = int(prediction > 0.5)
    
#     return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})

# if __name__ == '__main__':
#     app.run(debug=True)







# # # import streamlit as st
# # # import numpy as np
# # # import pandas as pd
# # # import tensorflow as tf
# # # from sklearn.preprocessing import MinMaxScaler

# # # # Load the trained model
# # # model = tf.keras.models.load_model('rnn_model.h5')

# # # # Define feature names based on your dataset
# # # feature_names = ['Year', 'Month', 'Max_Temp', 'Min_Temp', 'Rainfall', 'Relative_Humidity', 
# # #                  'Wind_Speed', 'Cloud_Coverage', 'Bright_Sunshine', 'Station_Number', 'X_COR', 
# # #                  'Y_COR', 'LATITUDE', 'LONGITUDE', 'ALT', 'Period']

# # # # Load data for scaling
# # # data = pd.read_csv('FloodPrediction.csv')

# # # # Function to scale input features
# # # def scale_features(features, data):
# # #     scaler = MinMaxScaler(feature_range=(0, 1))
# # #     data_features = data.iloc[:, 2:18]  
# # #     scaler.fit(data_features)
# # #     scaled_features = scaler.transform([features])
# # #     return scaled_features

# # # # Authentication check
# # # def check_login(username, password):

# # #     return username == "admin" and password == "Umair@720"

# # # # Initialize session state variables for login status
# # # if 'logged_in' not in st.session_state:
# # #     st.session_state['logged_in'] = False
# # # if 'username' not in st.session_state:
# # #     st.session_state['username'] = ''
# # # if 'password' not in st.session_state:
# # #     st.session_state['password'] = ''

# # # # Login interface
# # # if not st.session_state['logged_in']:
# # #     st.title('Welcome to Flood Prediction')
# # #     st.session_state['username'] = st.text_input('Username')
# # #     st.session_state['password'] = st.text_input('Password', type='password')
# # #     if st.button('Login'):
# # #         if check_login(st.session_state['username'], st.session_state['password']):
# # #             st.session_state['logged_in'] = True
# # #             st.success('Login successful')
# # #         else:
# # #             st.error('Invalid username or password')

# # # # Main interface
# # # if st.session_state['logged_in']:
# # #     st.title('Flood Prediction')
# # #     st.write("Enter the features to predict if there will be a flood:")

# # #     # Collect user inputs for each feature
# # #     user_inputs = []
# # #     for feature in feature_names:
# # #         if feature == 'Year':
            
# # #             value = st.number_input(f'Enter {feature}:', min_value=1983, max_value=2024, value=2013)
# # #         else:
# # #             value = st.number_input(f'Enter {feature}:', min_value=float(data[feature].min()), 
# # #                                     max_value=float(data[feature].max()), 
# # #                                     value=float(data[feature].mean()))
# # #         user_inputs.append(value)

# # #     # Convert user inputs to a NumPy array and scale the features
# # #     user_inputs_array = np.array(user_inputs)
# # #     scaled_inputs = scale_features(user_inputs_array, data)

# # #     # Reshape the inputs for the RNN model
# # #     X_rnn_input = scaled_inputs.reshape(1, 1, -1)

# # #     # Predict flood
# # #     if st.button('Predict Flood'):
# # #         prediction = model.predict(X_rnn_input).flatten()
# # #         binary_prediction = int(prediction > 0.5)
# # #         st.write(f'Prediction: {"Flood" if binary_prediction else "No Flood"}')

# # #     # Visualize user inputs
# # #     st.subheader('Input Features')
# # #     input_df = pd.DataFrame([user_inputs], columns=feature_names)
# # #     st.write(input_df)

# # #     # Logout button
# # #     if st.button('Logout'):
# # #         st.session_state['logged_in'] = False
# # #         st.session_state['username'] = ''
# # #         st.session_state['password'] = ''
# # #         st.success('Logged out successfully')
# # # else:
# # #     st.warning('Please log in to access the prediction interface.')
# # #     st.warning ('Contact ERP Team for any issues. \n \n  fa20-bscs-460@lgu.edu.pk')

# # from flask import Flask, request, jsonify
# # from flask_cors import CORS
# # import numpy as np
# # import pandas as pd
# # import tensorflow as tf
# # from sklearn.preprocessing import MinMaxScaler

# # app = Flask(__name__)
# # CORS(app)


# # model = tf.keras.models.load_model('new_rnn_model.h5')


# # data = pd.read_csv('FloodPrediction.csv')
# # feature_names = ['Year', 'Month', 'Rainfall', 'Relative_Humidity', 'Wind_Speed', 'Cloud_Coverage']

# # def scale_features(features, data):
# #     scaler = MinMaxScaler(feature_range=(0, 1))
# #     data_features = data[feature_names].copy() 
# #     scaler.fit(data_features)
# #     scaled_features = scaler.transform([features])
# #     return scaled_features

# # @app.route('/predict', methods=['POST'])
# # def predict():
# #     req_data = request.get_json()
# #     features = [req_data[feature] for feature in feature_names]
    
    
# #     scaled_inputs = scale_features(features, data)
# #     print(f"Scaled inputs: {scaled_inputs}")   
# #     X_rnn_input = scaled_inputs.reshape(1, 1, -1)
   
# #     prediction = model.predict(X_rnn_input).flatten()
# #     print(f"Raw prediction: {prediction}")  
# #     binary_prediction = int(prediction > 0.5)
    
# #     return jsonify({'prediction': 'Flood' if binary_prediction else 'No Flood'})

# # if __name__ == '__main__':
# #     app.run(debug=True)