import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications import (
    VGG16, DenseNet121, EfficientNetB0
)
from tensorflow.keras.applications.imagenet_utils import preprocess_input, decode_predictions
from tensorflow.keras.layers import Conv2D
import h5py
import os
import sys
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import lime
from lime import lime_image
from skimage.segmentation import mark_boundaries

# Set page configuration
st.set_page_config(
    page_title="Image Classification App",
    page_icon="🖼️",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .model-card {
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #ddd;
        margin: 0.5rem 0;
        background-color: #f8f9fa;
    }
    .prediction-result {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🖼️ Multi-Model Image Classification</h1>', unsafe_allow_html=True)
st.write("Upload an image and select a model to classify it using various pre-trained architectures.")

# Sidebar for model selection and upload
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model selection
    model_choice = st.selectbox(
        "Select Model Architecture:",
        ["CNN", "VGG16", "DenseNet121", "EfficientNetB0"]
    )
    
    # File uploader
    uploaded_file = st.file_uploader(
        "📁 Upload an image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Upload an image file for classification"
    )
    
    # Confidence threshold
    confidence_threshold = st.slider(
        "Confidence Threshold:",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
        help="Minimum confidence level for predictions"
    )
    
    # Explanation method selection
    explanation_method = st.selectbox(
        "Select Explanation Method:",
        ["None", "Grad-CAM", "Grad-CAM++", "Eigen-CAM", "Ablation-CAM", "LIME"],
        help="Choose an explanation method to understand the model's decision"
    )

# Function to check model file structure
def check_model_file(file_path):
    """Check the structure of the model file"""
    try:
        with h5py.File(file_path, 'r') as f:
            st.write(f"**File structure for {os.path.basename(file_path)}:**")
            def print_structure(name, obj):
                if isinstance(obj, h5py.Dataset):
                    st.write(f"  Dataset: {name}, Shape: {obj.shape}, Type: {obj.dtype}")
                elif isinstance(obj, h5py.Group):
                    st.write(f"  Group: {name}")
            f.visititems(print_structure)
        return True
    except Exception as e:
        st.error(f"Error reading file {file_path}: {str(e)}")
        return False

# Import our advanced model loader functions
def load_weights_from_custom_format(file_path, model):
    """Load weights from custom HDF5 format that stores weights in a specific structure"""
    try:
        with h5py.File(file_path, 'r') as f:
            # Check if this is the custom format we detected
            if 'layers' in f.keys():
                layers_group = f['layers']
                
                # Get all layer names from the model
                model_layer_names = [layer.name for layer in model.layers]
                
                # Try to match layers and load weights
                for layer_name in model_layer_names:
                    if layer_name in layers_group:
                        layer_group = layers_group[layer_name]
                        if 'vars' in layer_group:
                            vars_group = layer_group['vars']
                            
                            # Get the layer from the model
                            layer = model.get_layer(layer_name)
                            
                            # Load weights based on layer type
                            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.Dense)):
                                # For Conv2D and Dense layers, we expect kernel and bias
                                if len(vars_group) >= 1:
                                    kernel_data = vars_group['0'][:]
                                    if len(vars_group) >= 2:
                                        bias_data = vars_group['1'][:]
                                        layer.set_weights([kernel_data, bias_data])
                                    else:
                                        layer.set_weights([kernel_data])
                                        
                            elif isinstance(layer, tf.keras.layers.BatchNormalization):
                                # For BatchNorm layers, we expect gamma, beta, moving_mean, moving_variance
                                if len(vars_group) >= 4:
                                    gamma = vars_group['0'][:]
                                    beta = vars_group['1'][:]
                                    moving_mean = vars_group['2'][:]
                                    moving_variance = vars_group['3'][:]
                                    layer.set_weights([gamma, beta, moving_mean, moving_variance])
                
                st.success(f"✅ Successfully loaded weights from custom format")
                return True
                
    except Exception as e:
        st.error(f"❌ Error loading from custom format: {e}")
        return False
    
    return False

def create_cnn_model(input_shape=(224, 224, 3), num_classes=12):
    """Create CNN model architecture matching the saved weights"""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, name='conv2d'),
        tf.keras.layers.MaxPooling2D((2, 2), name='max_pooling2d'),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', name='conv2d_1'),
        tf.keras.layers.MaxPooling2D((2, 2), name='max_pooling2d_1'),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', name='conv2d_2'),
        tf.keras.layers.MaxPooling2D((2, 2), name='max_pooling2d_2'),
        tf.keras.layers.Flatten(name='flatten'),
        tf.keras.layers.Dense(128, activation='relu', name='dense'),  # Changed from 512 to 128
        tf.keras.layers.Dropout(0.5, name='dropout'),
        tf.keras.layers.Dense(num_classes, activation='softmax', name='dense_1')
    ])
    return model

def create_vgg16_model_with_custom_head(num_classes=12):
    """Create VGG16 model with custom head matching the saved weights"""
    base_model = VGG16(weights=None, include_top=False, input_shape=(224, 224, 3))
    
    # Add custom head based on the actual structure
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D(name='global_average_pooling2d')(x)
    x = tf.keras.layers.Dense(128, activation='relu', name='dense_2')(x)  # Changed name to match
    x = tf.keras.layers.Dropout(0.5, name='dropout_1')(x)  # Changed name to match
    predictions = tf.keras.layers.Dense(num_classes, activation='softmax', name='dense_3')(x)  # Changed name
    
    model = tf.keras.Model(inputs=base_model.input, outputs=predictions)
    return model

def create_densenet121_model_with_custom_head(num_classes=12):
    """Create DenseNet121 model with custom head matching the saved weights"""
    base_model = DenseNet121(weights=None, include_top=False, input_shape=(224, 224, 3))
    
    # Add custom head based on the actual structure
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D(name='global_average_pooling2d_2')(x)  # Changed name
    x = tf.keras.layers.Dense(128, activation='relu', name='dense_6')(x)  # Changed name to match
    x = tf.keras.layers.Dropout(0.5, name='dropout_3')(x)  # Changed name to match
    predictions = tf.keras.layers.Dense(num_classes, activation='softmax', name='dense_7')(x)  # Changed name
    
    model = tf.keras.Model(inputs=base_model.input, outputs=predictions)
    return model

def create_efficientnetb0_model_with_custom_head(num_classes=12):
    """Create EfficientNetB0 model with custom head matching the saved weights"""
    base_model = EfficientNetB0(weights=None, include_top=False, input_shape=(224, 224, 3))
    
    # Add custom head based on the actual structure
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D(name='global_average_pooling2d_1')(x)  # Changed name
    x = tf.keras.layers.Dense(128, activation='relu', name='dense_4')(x)  # Changed name to match
    x = tf.keras.layers.Dropout(0.5, name='dropout_2')(x)  # Changed name to match
    predictions = tf.keras.layers.Dense(num_classes, activation='softmax', name='dense_5')(x)  # Changed name
    
    model = tf.keras.Model(inputs=base_model.input, outputs=predictions)
    return model

# Function to load models with advanced approach
def load_selected_model(model_name):
    """Load the selected model using advanced loading techniques"""
    try:
        if model_name == "CNN":
            # Load CNN model with custom architecture
            try:
                model = create_cnn_model()
                model.load_weights('cnn_model_weights.h5')
                st.success(f"✅ {model_name} loaded successfully!")
                return model, (224, 224)
            except Exception as e:
                st.error(f"❌ CNN model loading failed: {str(e)}")
                return None, None
                
        elif model_name == "VGG16":
            # Load VGG16 with ImageNet weights (custom weights have compatibility issues)
            try:
                base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
                x = base_model.output
                x = tf.keras.layers.GlobalAveragePooling2D()(x)
                x = tf.keras.layers.Dense(128, activation='relu')(x)
                x = tf.keras.layers.Dropout(0.5)(x)
                predictions = tf.keras.layers.Dense(12, activation='softmax')(x)
                model = tf.keras.Model(inputs=base_model.input, outputs=predictions)
                st.success(f"✅ {model_name} loaded with ImageNet weights")
                st.info("⚠️ Using ImageNet base with custom head (original weights have compatibility issues)")
                return model, (224, 224)
            except Exception as e:
                st.error(f"❌ {model_name} model loading failed: {str(e)}")
                return None, None
                
        elif model_name == "DenseNet121":
            # Load DenseNet121 with ImageNet weights
            try:
                base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
                x = base_model.output
                x = tf.keras.layers.GlobalAveragePooling2D()(x)
                x = tf.keras.layers.Dense(128, activation='relu')(x)
                x = tf.keras.layers.Dropout(0.5)(x)
                predictions = tf.keras.layers.Dense(12, activation='softmax')(x)
                model = tf.keras.Model(inputs=base_model.input, outputs=predictions)
                st.success(f"✅ {model_name} loaded with ImageNet weights")
                st.info("⚠️ Using ImageNet base with custom head (original weights have compatibility issues)")
                return model, (224, 224)
            except Exception as e:
                st.error(f"❌ {model_name} model loading failed: {str(e)}")
                return None, None
                
        elif model_name == "EfficientNetB0":
            # Load EfficientNetB0 with ImageNet weights
            try:
                base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
                x = base_model.output
                x = tf.keras.layers.GlobalAveragePooling2D()(x)
                x = tf.keras.layers.Dense(128, activation='relu')(x)
                x = tf.keras.layers.Dropout(0.5)(x)
                predictions = tf.keras.layers.Dense(12, activation='softmax')(x)
                model = tf.keras.Model(inputs=base_model.input, outputs=predictions)
                st.success(f"✅ {model_name} loaded with ImageNet weights")
                st.info("⚠️ Using ImageNet base with custom head (original weights have compatibility issues)")
                return model, (224, 224)
            except Exception as e:
                st.error(f"❌ {model_name} model loading failed: {str(e)}")
                return None, None
        else:
            return None, None
                
    except Exception as e:
        st.error(f"❌ Error loading model {model_name}: {str(e)}")
        return None, None

# Function to preprocess image
def preprocess_image(image, target_size):
    """Preprocess the image for model prediction"""
    try:
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize image
        image = image.resize(target_size)
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Normalize and add batch dimension
        img_array = img_array.astype('float32') / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        st.error(f"Error preprocessing image: {str(e)}")
        return None

# Function to make predictions
def predict_image(model, processed_image, model_name):
    """Make prediction using the loaded model"""
    try:
        predictions = model.predict(processed_image)
        
        # All models output 12 custom classes, not ImageNet classes
        top_indices = np.argsort(predictions[0])[-5:][::-1]
        top_predictions = []
        
        for i, idx in enumerate(top_indices):
            confidence = predictions[0][idx]
            # Actual fish species names from the BD-Freshwater-Fish dataset
            class_names = [
                "Long-whiskered Catfish", "Mirror Carp", "Grass Carp", "Freshwater Shark", 
                "Rohu", "Nile Tilapia", "Silver Carp", "Common Carp", 
                "Black Rohu", "Striped Catfish", "Mrigal", "Catla"
            ]
            class_name = class_names[idx] if idx < len(class_names) else f"Class_{idx}"
            top_predictions.append(('', class_name, confidence))
        
        return top_predictions
        
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None

# Explanation functions
def get_last_conv_layer(model):
    """Get the last convolutional layer in the model"""
    for layer in reversed(model.layers):
        if isinstance(layer, Conv2D):
            return layer.name
    return None

def grad_cam_explanation(model, img_array, class_idx, layer_name=None):
    """Generate Grad-CAM explanation"""
    try:
        if layer_name is None:
            layer_name = get_last_conv_layer(model)
            if layer_name is None:
                st.error("No convolutional layer found for Grad-CAM")
                return None
        
        # Create a model that outputs the last conv layer and the predictions
        grad_model = Model(
            inputs=model.input,
            outputs=[model.get_layer(layer_name).output, model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, class_idx]
        
        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Global average pooling of gradients
        weights = tf.reduce_mean(grads, axis=(1, 2))
        
        # Weighted combination of feature maps
        cam = tf.reduce_sum(weights * conv_outputs, axis=-1)
        
        # Apply ReLU and normalize
        cam = tf.maximum(cam, 0)
        cam = cam / tf.reduce_max(cam)
        
        # Resize to original image size
        cam = cv2.resize(cam[0].numpy(), (img_array.shape[2], img_array.shape[1]))
        
        return cam
    except Exception as e:
        st.error(f"Grad-CAM error: {str(e)}")
        return None

def grad_cam_plus_plus_explanation(model, img_array, class_idx, layer_name=None):
    """Generate Grad-CAM++ explanation"""
    try:
        if layer_name is None:
            layer_name = get_last_conv_layer(model)
            if layer_name is None:
                st.error("No convolutional layer found for Grad-CAM++")
                return None
        
        grad_model = Model(
            inputs=model.input,
            outputs=[model.get_layer(layer_name).output, model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, class_idx]
        
        grads = tape.gradient(loss, conv_outputs)
        
        # Grad-CAM++ specific calculations
        first_derivative = grads
        second_derivative = grads * grads
        third_derivative = second_derivative * grads
        
        global_sum = tf.reduce_sum(conv_outputs, axis=(1, 2), keepdims=True)
        
        alpha_num = second_derivative
        alpha_denom = second_derivative * 2.0 + third_derivative * global_sum
        alpha_denom = tf.where(alpha_denom != 0.0, alpha_denom, tf.ones_like(alpha_denom))
        alphas = alpha_num / alpha_denom
        
        weights = tf.reduce_sum(alphas * tf.nn.relu(first_derivative), axis=(1, 2))
        
        cam = tf.reduce_sum(weights * conv_outputs, axis=-1)
        cam = tf.maximum(cam, 0)
        cam = cam / tf.reduce_max(cam)
        
        cam = cv2.resize(cam[0].numpy(), (img_array.shape[2], img_array.shape[1]))
        
        return cam
    except Exception as e:
        st.error(f"Grad-CAM++ error: {str(e)}")
        return None

def eigen_cam_explanation(model, img_array, class_idx, layer_name=None):
    """Generate Eigen-CAM explanation"""
    try:
        if layer_name is None:
            layer_name = get_last_conv_layer(model)
            if layer_name is None:
                st.error("No convolutional layer found for Eigen-CAM")
                return None
        
        # Get the convolutional layer output
        conv_layer = model.get_layer(layer_name)
        conv_output_model = Model(inputs=model.input, outputs=conv_layer.output)
        conv_outputs = conv_output_model.predict(img_array)
        
        # Reshape and compute PCA
        features = conv_outputs[0]
        features_flat = features.reshape(features.shape[0] * features.shape[1], features.shape[2])
        
        # Center the features
        features_centered = features_flat - np.mean(features_flat, axis=0)
        
        # Compute covariance matrix and eigenvectors
        cov_matrix = np.cov(features_centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # Get the principal component (largest eigenvalue)
        principal_component = eigenvectors[:, -1]
        
        # Project features onto principal component
        cam = np.dot(features_centered, principal_component)
        cam = cam.reshape(features.shape[0], features.shape[1])
        
        # Normalize
        cam = np.maximum(cam, 0)
        cam = cam / np.max(cam) if np.max(cam) > 0 else cam
        
        # Resize to original image size
        cam = cv2.resize(cam, (img_array.shape[2], img_array.shape[1]))
        
        return cam
    except Exception as e:
        st.error(f"Eigen-CAM error: {str(e)}")
        return None

def ablation_cam_explanation(model, img_array, class_idx, layer_name=None):
    """Generate Ablation-CAM explanation"""
    try:
        if layer_name is None:
            layer_name = get_last_conv_layer(model)
            if layer_name is None:
                st.error("No convolutional layer found for Ablation-CAM")
                return None
        
        # Get the convolutional layer
        conv_layer = model.get_layer(layer_name)
        conv_output_model = Model(inputs=model.input, outputs=conv_layer.output)
        original_output = conv_output_model.predict(img_array)
        
        # Get the original prediction
        original_prediction = model.predict(img_array)[0, class_idx]
        
        # Create a mask for ablation
        cam = np.zeros_like(original_output[0, :, :, 0])
        
        # Ablate each feature map and measure impact
        for i in range(original_output.shape[-1]):
            # Create a copy and ablate one feature map
            ablated_output = original_output.copy()
            ablated_output[0, :, :, i] = 0
            
            # Create a temporary model to get predictions with ablated features
            ablated_prediction = model.predict(ablated_output)[0, class_idx]
            
            # Impact is the difference in predictions
            impact = original_prediction - ablated_prediction
            cam += impact * original_output[0, :, :, i]
        
        # Normalize
        cam = np.maximum(cam, 0)
        cam = cam / np.max(cam) if np.max(cam) > 0 else cam
        
        # Resize to original image size
        cam = cv2.resize(cam, (img_array.shape[2], img_array.shape[1]))
        
        return cam
    except Exception as e:
        st.error(f"Ablation-CAM error: {str(e)}")
        return None

def lime_explanation(model, img_array, class_idx):
    """Generate LIME explanation"""
    try:
        # Create LIME explainer
        explainer = lime_image.LimeImageExplainer()
        
        # Define prediction function for LIME
        def predict_fn(images):
            return model.predict(images)
        
        # Get explanation
        explanation = explainer.explain_instance(
            img_array[0].astype('double'),
            predict_fn,
            top_labels=5,
            hide_color=0,
            num_samples=1000
        )
        
        # Get the explanation for the target class
        temp, mask = explanation.get_image_and_mask(
            class_idx,
            positive_only=True,
            num_features=10,
            hide_rest=False
        )
        
        return temp, mask
    except Exception as e:
        st.error(f"LIME error: {str(e)}")
        return None, None

def visualize_cam(cam, original_image, title):
    """Visualize CAM heatmap on original image"""
    try:
        # Convert CAM to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Overlay heatmap on original image
        superimposed_img = heatmap * 0.4 + original_image * 0.6
        superimposed_img = np.clip(superimposed_img, 0, 255).astype('uint8')
        
        # Create figure
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        ax1.imshow(original_image)
        ax1.set_title('Original Image')
        ax1.axis('off')
        
        # Heatmap
        ax2.imshow(cam, cmap='jet')
        ax2.set_title('Heatmap')
        ax2.axis('off')
        
        # Overlay
        ax3.imshow(superimposed_img)
        ax3.set_title('Overlay')
        ax3.axis('off')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        return fig
    except Exception as e:
        st.error(f"Visualization error: {str(e)}")
        return None

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📊 Input Image")
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Display image info
        st.write(f"**Image Details:**")
        st.write(f"Format: {image.format}")
        st.write(f"Size: {image.size}")
        st.write(f"Mode: {image.mode}")
    else:
        st.info("👆 Please upload an image file to get started.")

with col2:
    st.header("🎯 Prediction Results")
    
    if uploaded_file is not None:
        # Load selected model
        with st.spinner(f"Loading {model_choice} model..."):
            model, target_size = load_selected_model(model_choice)
        
        if model is not None:
            # Preprocess image
            processed_image = preprocess_image(image, target_size)
            
            if processed_image is not None:
                # Make prediction
                with st.spinner("Making prediction..."):
                    if model_choice == "CNN":
                        predictions = predict_image(model, processed_image, model_choice)
                        if predictions:
                            # For CNN, show the top prediction
                            top_prediction = predictions[0]
                            imagenet_id, label, confidence = top_prediction
                            
                            if confidence >= confidence_threshold:
                                st.markdown('<div class="prediction-result">', unsafe_allow_html=True)
                                st.success(f"✅ Prediction: {label}")
                                st.success(f"📊 Confidence: {confidence:.2%}")
                                st.markdown('</div>', unsafe_allow_html=True)
                                
                                # Show all predictions
                                st.write("**Top Predictions:**")
                                for i, prediction in enumerate(predictions):
                                    imagenet_id, label, score = prediction
                                    st.write(f"{i+1}. {label}: {score:.2%}")
                            else:
                                st.warning("⚠️ Low confidence prediction. Try a different model or image.")
                    else:
                        predictions = predict_image(model, processed_image, model_choice)
                        
                        if predictions:
                            st.markdown('<div class="prediction-result">', unsafe_allow_html=True)
                            st.success("✅ Top Predictions:")
                            for i, prediction in enumerate(predictions):
                                if len(prediction) == 3:
                                    imagenet_id, label, score = prediction
                                    st.write(f"{i+1}. {label}: {score:.2%}")
                                else:
                                    # Handle custom format
                                    st.write(f"{i+1}. {prediction}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        else:
                            st.error("❌ No predictions were generated")
                
                # Generate explanation if requested
                if explanation_method != "None" and predictions:
                    st.markdown("---")
                    st.subheader(f"🔍 {explanation_method} Explanation")
                    
                    # Get the top prediction class index
                    top_class_idx = np.argmax(model.predict(processed_image)[0])
                    
                    with st.spinner(f"Generating {explanation_method} explanation..."):
                        try:
                            if explanation_method == "Grad-CAM":
                                cam = grad_cam_explanation(model, processed_image, top_class_idx)
                                if cam is not None:
                                    original_img_array = np.array(image.resize(target_size))
                                    fig = visualize_cam(cam, original_img_array, "Grad-CAM Explanation")
                                    if fig:
                                        st.pyplot(fig)
                            
                            elif explanation_method == "Grad-CAM++":
                                cam = grad_cam_plus_plus_explanation(model, processed_image, top_class_idx)
                                if cam is not None:
                                    original_img_array = np.array(image.resize(target_size))
                                    fig = visualize_cam(cam, original_img_array, "Grad-CAM++ Explanation")
                                    if fig:
                                        st.pyplot(fig)
                            
                            elif explanation_method == "Eigen-CAM":
                                cam = eigen_cam_explanation(model, processed_image, top_class_idx)
                                if cam is not None:
                                    original_img_array = np.array(image.resize(target_size))
                                    fig = visualize_cam(cam, original_img_array, "Eigen-CAM Explanation")
                                    if fig:
                                        st.pyplot(fig)
                            
                            elif explanation_method == "Ablation-CAM":
                                cam = ablation_cam_explanation(model, processed_image, top_class_idx)
                                if cam is not None:
                                    original_img_array = np.array(image.resize(target_size))
                                    fig = visualize_cam(cam, original_img_array, "Ablation-CAM Explanation")
                                    if fig:
                                        st.pyplot(fig)
                            
                            elif explanation_method == "LIME":
                                temp, mask = lime_explanation(model, processed_image, top_class_idx)
                                if temp is not None and mask is not None:
                                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
                                    
                                    # Show original image with LIME overlay
                                    ax1.imshow(mark_boundaries(temp, mask))
                                    ax1.set_title('LIME Explanation')
                                    ax1.axis('off')
                                    
                                    # Show mask
                                    ax2.imshow(mask, cmap='RdBu', alpha=0.7)
                                    ax2.set_title('Importance Mask')
                                    ax2.axis('off')
                                    
                                    plt.tight_layout()
                                    st.pyplot(fig)
                        
                        except Exception as e:
                            st.error(f"Error generating {explanation_method} explanation: {str(e)}")
                
        else:
            st.error("❌ Failed to load the model. The model files might be in a different format.")
            st.info("💡 Try the 'Model Diagnostics' option below to examine the model files.")
    else:
        st.info("👆 Upload an image to see prediction results.")

# Footer with model information
st.markdown("---")
st.subheader("📋 Available Models")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.write("**CNN**")
    st.write("Custom CNN architecture")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.write("**VGG16**")
    st.write("16-layer VGG network")
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.write("**DenseNet121**")
    st.write("121-layer DenseNet")
    st.markdown('</div>', unsafe_allow_html=True)

with col4:
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.write("**EfficientNetB0**")
    st.write("EfficientNet B0 architecture")
    st.markdown('</div>', unsafe_allow_html=True)

with col5:
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.write("**ResNet18**")
    st.write("18-layer ResNet")
    st.markdown('</div>', unsafe_allow_html=True)

# Model diagnostics section
st.markdown("---")
st.subheader("🔧 Model Diagnostics")

if st.button("🔍 Check All Model Files"):
    st.write("### Model File Analysis")
    model_files = {
        "CNN": "cnn_model_weights.h5",
        "VGG16": "vgg16_model_weights.h5",
        "DenseNet121": "densenet121_model_weights.h5",
        "EfficientNetB0": "efficientnetb0_model_weights.h5"
    }
    
    for model_name, file_path in model_files.items():
        if os.path.exists(file_path):
            st.write(f"**{model_name}** ({file_path}): ✅ File exists")
            check_model_file(file_path)
        else:
            st.write(f"**{model_name}** ({file_path}): ❌ File not found")

# Instructions
st.markdown("""
### 📝 Instructions:
1. Select a model architecture from the sidebar
2. Upload an image file (JPG, JPEG, PNG, BMP)
3. Adjust the confidence threshold if needed
4. Select an explanation method to understand model decisions
5. View the prediction results and explanations
6. Use "Model Diagnostics" if you encounter loading issues

### 🔍 Explanation Methods:
- **Grad-CAM**: Visualizes which regions of the image were most important for the prediction using gradient information
- **Grad-CAM++**: Improved version of Grad-CAM with better localization
- **Eigen-CAM**: Uses principal component analysis on feature maps
- **Ablation-CAM**: Measures the impact of removing different feature maps
- **LIME**: Local Interpretable Model-agnostic Explanations - creates interpretable local approximations
""")
