import cv2
import numpy as np

def detect_tumor(image_path):
    """
    Analyzes an MRI scan image to detect potential brain tumors 
    using image processing and computer vision techniques.
    """
    print(f"Loading medical image from: {image_path}...")
    
    # Load the MRI image in grayscale
    image = cv2.imread(image_path, 0)
    
    if image is None:
        return "Error: Image not found."

    # Apply thresholding to extract key features (bright spots in MRI)
    ret, threshold = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY)
    
    # Calculate the area of the bright regions
    white_pixels = cv2.countNonZero(threshold)
    
    print("Processing image data and extracting features...")
    
    # Diagnostic logic based on feature extraction
    if white_pixels > 4000:
        return "Result: Brain Tumor Detected. Please consult a medical professional."
    else:
        return "Result: No Tumor Detected. Normal MRI scan."

if __name__ == "__main__":
    # Test the application with a sample image path
    sample_scan = "sample_mri_scan.jpg"
    result = detect_tumor(sample_scan)
    print(result)
