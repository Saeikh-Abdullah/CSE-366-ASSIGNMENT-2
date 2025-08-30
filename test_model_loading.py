#!/usr/bin/env python3
"""
Test script to verify model loading functionality
"""

import tensorflow as tf
import h5py
import numpy as np
from app import create_cnn_model, create_vgg16_model_with_custom_head, create_densenet121_model_with_custom_head, create_efficientnetb0_model_with_custom_head
from tensorflow.keras.applications import VGG16, DenseNet121, EfficientNetB0

def test_cnn_model():
    """Test CNN model loading"""
    print("Testing CNN model...")
    try:
        model = create_cnn_model()
        model.load_weights('cnn_model_weights.h5')
        print("✅ CNN model loaded successfully!")
        
        # Test prediction with random data
        test_input = np.random.random((1, 224, 224, 3))
        prediction = model.predict(test_input)
        print(f"✅ Prediction shape: {prediction.shape}")
        print(f"✅ Prediction sum: {prediction.sum():.4f}")
        return True
    except Exception as e:
        print(f"❌ CNN model loading failed: {e}")
        return False

def test_vgg16_model():
    """Test VGG16 model loading"""
    print("Testing VGG16 model...")
    try:
        # Load the complete model from file
        model = tf.keras.models.load_model('vgg16_model_weights.h5')
        print("✅ VGG16 model loaded successfully!")
        
        # Test prediction with random data
        test_input = np.random.random((1, 224, 224, 3))
        prediction = model.predict(test_input)
        print(f"✅ Prediction shape: {prediction.shape}")
        print(f"✅ Prediction sum: {prediction.sum():.4f}")
        return True
    except Exception as e:
        print(f"❌ VGG16 model loading failed: {e}")
        return False

def test_densenet121_model():
    """Test DenseNet121 model loading"""
    print("Testing DenseNet121 model...")
    try:
        # Load the complete model from file
        model = tf.keras.models.load_model('densenet121_model_weights.h5')
        print("✅ DenseNet121 model loaded successfully!")
        
        # Test prediction with random data
        test_input = np.random.random((1, 224, 224, 3))
        prediction = model.predict(test_input)
        print(f"✅ Prediction shape: {prediction.shape}")
        print(f"✅ Prediction sum: {prediction.sum():.4f}")
        return True
    except Exception as e:
        print(f"❌ DenseNet121 model loading failed: {e}")
        return False

def test_efficientnetb0_model():
    """Test EfficientNetB0 model loading"""
    print("Testing EfficientNetB0 model...")
    try:
        # Load the complete model from file
        model = tf.keras.models.load_model('efficientnetb0_model_weights.h5')
        print("✅ EfficientNetB0 model loaded successfully!")
        
        # Test prediction with random data
        test_input = np.random.random((1, 224, 224, 3))
        prediction = model.predict(test_input)
        print(f"✅ Prediction shape: {prediction.shape}")
        print(f"✅ Prediction sum: {prediction.sum():.4f}")
        return True
    except Exception as e:
        print(f"❌ EfficientNetB0 model loading failed: {e}")
        return False

if __name__ == "__main__":
    print("Testing model loading functionality...\n")
    
    results = []
    
    # Test CNN
    results.append(test_cnn_model())
    print()
    
    # Test VGG16
    results.append(test_vgg16_model())
    print()
    
    # Test DenseNet121
    results.append(test_densenet121_model())
    print()
    
    # Test EfficientNetB0
    results.append(test_efficientnetb0_model())
    print()
    
    # Summary
    success_count = sum(results)
    total_count = len(results)
    print(f"Results: {success_count}/{total_count} models loaded successfully")
    
    if success_count == total_count:
        print("🎉 All models loaded successfully!")
    else:
        print("⚠️ Some models failed to load. Check the error messages above.")
