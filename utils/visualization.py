"""
Visualization utilities for face detection.
"""
import cv2
import numpy as np


def draw_detections(image, detections, color=(0, 255, 0), thickness=2):
    """
    Draw detection boxes on image.
    
    Args:
        image: Input image (BGR format)
        detections: List of (x, y, w, h, score) tuples
        color: Box color (B, G, R)
        thickness: Box line thickness
        
    Returns:
        Image with drawn boxes
    """
    vis_image = image.copy()
    
    for detection in detections:
        x, y, w, h, score = detection
        
        # Draw rectangle
        cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, thickness)
        
        # Draw score
        text = f"{score:.2f}"
        cv2.putText(vis_image, text, (x, y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return vis_image


def save_detections(image, detections, output_path):
    """
    Save image with detection boxes.
    
    Args:
        image: Input image (BGR format)
        detections: List of (x, y, w, h, score) tuples
        output_path: Output file path
    """
    vis_image = draw_detections(image, detections)
    cv2.imwrite(output_path, vis_image)
    print(f"Detection result saved to {output_path}")


def show_detections(image, detections, window_name="Detections"):
    """
    Display image with detection boxes.
    
    Args:
        image: Input image (BGR format)
        detections: List of (x, y, w, h, score) tuples
        window_name: Window name
    """
    vis_image = draw_detections(image, detections)
    cv2.imshow(window_name, vis_image)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
