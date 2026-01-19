"""
ComfyUI-HairDetailer: Hair detection, masking, and enhancement for ComfyUI
"""

import torch
import numpy as np
import cv2
from typing import Tuple, Dict, List, Any
import json


# ============================================================================
# HAIR COLOR RANGES (HSV)
# ============================================================================

HAIR_COLOR_RANGES = {
    "black": {
        "hsv_ranges": [((0, 0, 0), (180, 255, 50))],  # Very low value
    },
    "brown": {
        "hsv_ranges": [((0, 30, 20), (20, 255, 150))],  # Orange-red hues, medium value
    },
    "blonde": {
        "hsv_ranges": [((20, 20, 120), (35, 150, 255))],  # Yellow hues, high value
    },
    "red": {
        "hsv_ranges": [((0, 100, 80), (10, 255, 220)), ((170, 100, 80), (180, 255, 220))],  # Red wrap
    },
    "white": {
        "hsv_ranges": [((0, 0, 200), (180, 30, 255))],  # Very high value, low saturation
    },
    "gray": {
        "hsv_ranges": [((0, 0, 50), (180, 50, 200))],  # Low saturation, medium value
    },
}


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert PyTorch tensor (B, H, W, C) float [0, 1] to NumPy (H, W, C) uint8 [0, 255]"""
    # Take first batch item
    if len(tensor.shape) == 4:
        tensor = tensor[0]

    # Convert to numpy
    img = tensor.cpu().numpy()

    # Scale to [0, 255] and convert to uint8
    img = (img * 255).astype(np.uint8)

    return img


def numpy_to_tensor(img: np.ndarray) -> torch.Tensor:
    """Convert NumPy (H, W, C) uint8 [0, 255] to PyTorch tensor (1, H, W, C) float [0, 1]"""
    # Ensure 3 channels
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    # Scale to [0, 1]
    img = img.astype(np.float32) / 255.0

    # Add batch dimension
    tensor = torch.from_numpy(img).unsqueeze(0)

    return tensor


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    """Convert NumPy mask (H, W) to PyTorch tensor (1, H, W) float [0, 1]"""
    # Ensure 2D
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]

    # Normalize to [0, 1]
    mask = mask.astype(np.float32) / 255.0

    # Add batch dimension
    tensor = torch.from_numpy(mask).unsqueeze(0)

    return tensor


def tensor_to_mask(tensor: torch.Tensor) -> np.ndarray:
    """Convert PyTorch tensor (1, H, W) or (B, H, W) float [0, 1] to NumPy (H, W) uint8 [0, 255]"""
    # Take first batch item
    if len(tensor.shape) == 3:
        tensor = tensor[0]

    # Convert to numpy
    mask = tensor.cpu().numpy()

    # Scale to [0, 255]
    mask = (mask * 255).astype(np.uint8)

    return mask


def apply_morphology(mask: np.ndarray, operation: int, kernel_size: int, iterations: int = 1) -> np.ndarray:
    """Apply morphological operation to mask"""
    if iterations <= 0 or kernel_size <= 0:
        return mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, operation, kernel, iterations=iterations)


def feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Apply Gaussian blur to mask edges for feathering"""
    if radius <= 0:
        return mask

    # Ensure odd kernel size
    if radius % 2 == 0:
        radius += 1

    return cv2.GaussianBlur(mask, (radius, radius), 0)


def expand_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Expand or contract mask by N pixels"""
    if pixels == 0:
        return mask

    kernel_size = abs(pixels) * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    if pixels > 0:
        return cv2.dilate(mask, kernel, iterations=1)
    else:
        return cv2.erode(mask, kernel, iterations=1)


def create_preview(image: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int] = (0, 100, 255)) -> np.ndarray:
    """Create preview image with colored overlay"""
    # Ensure mask is 2D
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]

    # Create colored overlay
    overlay = image.copy()
    overlay[mask > 127] = color

    # Blend with original
    alpha = 0.4
    preview = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)

    return preview


# ============================================================================
# DETECTION ALGORITHMS
# ============================================================================

def detect_hair_color_based(image: np.ndarray, hair_color: str, sensitivity: float) -> np.ndarray:
    """Detect hair using color-based method (HSV ranges)"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    mask = np.zeros(image.shape[:2], dtype=np.uint8)

    # Get color ranges
    if hair_color == "all":
        color_list = list(HAIR_COLOR_RANGES.keys())
    elif hair_color == "auto":
        # Simple auto-detection: use all ranges and combine
        color_list = list(HAIR_COLOR_RANGES.keys())
    else:
        color_list = [hair_color]

    # Apply each color range
    for color in color_list:
        if color in HAIR_COLOR_RANGES:
            for (lower, upper) in HAIR_COLOR_RANGES[color]["hsv_ranges"]:
                # Adjust ranges based on sensitivity
                lower = np.array(lower)
                upper = np.array(upper)

                # Apply mask
                color_mask = cv2.inRange(hsv, lower, upper)
                mask = cv2.bitwise_or(mask, color_mask)

    # Apply sensitivity adjustment
    if sensitivity != 1.0:
        # Dilate/erode based on sensitivity
        kernel_size = max(3, int(5 * sensitivity))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        if sensitivity > 1.0:
            mask = cv2.dilate(mask, kernel, iterations=1)
        elif sensitivity < 1.0:
            mask = cv2.erode(mask, kernel, iterations=1)

    return mask


def detect_hair_edge_based(image: np.ndarray, sensitivity: float) -> np.ndarray:
    """Detect hair using edge-based method (high edge density)"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Sobel edge detection
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)

    # Calculate gradient magnitude
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    magnitude = np.uint8(magnitude / magnitude.max() * 255)

    # Threshold based on sensitivity
    threshold_value = int(50 / sensitivity)
    _, mask = cv2.threshold(magnitude, threshold_value, 255, cv2.THRESH_BINARY)

    # Morphological operations to connect strands
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return mask


def detect_hair_texture_based(image: np.ndarray, sensitivity: float) -> np.ndarray:
    """Detect hair using texture-based method (Gabor filters)"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Apply multiple Gabor filters at different orientations
    num_orientations = 8
    texture_response = np.zeros_like(gray, dtype=np.float32)

    for theta in np.linspace(0, np.pi, num_orientations):
        # Create Gabor kernel
        kernel = cv2.getGaborKernel(
            ksize=(21, 21),
            sigma=5.0,
            theta=theta,
            lambd=10.0,
            gamma=0.5,
            psi=0
        )

        # Apply filter
        filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
        texture_response += np.abs(filtered)

    # Normalize
    texture_response = texture_response / num_orientations
    texture_response = np.uint8(texture_response / texture_response.max() * 255)

    # Threshold based on sensitivity
    threshold_value = int(30 / sensitivity)
    _, mask = cv2.threshold(texture_response, threshold_value, 255, cv2.THRESH_BINARY)

    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return mask


def detect_hair_combined(image: np.ndarray, hair_color: str, sensitivity: float) -> np.ndarray:
    """Detect hair using combined method (color + edge + texture)"""
    # Get all three masks
    color_mask = detect_hair_color_based(image, hair_color, sensitivity)
    edge_mask = detect_hair_edge_based(image, sensitivity)
    texture_mask = detect_hair_texture_based(image, sensitivity)

    # Weighted combination
    # Color is most reliable, edges help with boundaries, texture fills gaps
    combined = (
        color_mask.astype(np.float32) * 0.5 +
        edge_mask.astype(np.float32) * 0.3 +
        texture_mask.astype(np.float32) * 0.2
    )

    # Threshold
    combined = np.uint8(combined)
    _, mask = cv2.threshold(combined, 127, 255, cv2.THRESH_BINARY)

    return mask


# ============================================================================
# NODE 1: HairDetector (Basic)
# ============================================================================

class HairDetector:
    """Detect hair regions and generate mask using traditional CV methods"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "method": (["combined", "color", "edge", "texture"], {"default": "combined"}),
                "hair_color": (["auto", "black", "brown", "blonde", "red", "white", "gray", "all"], {"default": "auto"}),
                "sensitivity": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.1}),
                "blur_radius": ("INT", {"default": 5, "min": 0, "max": 21, "step": 2}),
                "morph_iterations": ("INT", {"default": 2, "min": 0, "max": 10, "step": 1}),
                "expand_mask": ("INT", {"default": 0, "min": -20, "max": 20, "step": 1}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("hair_mask", "preview", "method_info")
    FUNCTION = "detect_hair"
    CATEGORY = "image/hair"

    def detect_hair(self, image, method, hair_color, sensitivity, blur_radius, morph_iterations, expand_mask, threshold):
        # Convert tensor to numpy
        img_np = tensor_to_numpy(image)

        # Detect hair based on method
        if method == "color":
            mask = detect_hair_color_based(img_np, hair_color, sensitivity)
            method_used = f"color-based ({hair_color})"
        elif method == "edge":
            mask = detect_hair_edge_based(img_np, sensitivity)
            method_used = "edge-based"
        elif method == "texture":
            mask = detect_hair_texture_based(img_np, sensitivity)
            method_used = "texture-based"
        else:  # combined
            mask = detect_hair_combined(img_np, hair_color, sensitivity)
            method_used = f"combined ({hair_color})"

        # Apply morphological operations
        if morph_iterations > 0:
            # CLOSE: fill holes
            mask = apply_morphology(mask, cv2.MORPH_CLOSE, 5, morph_iterations)
            # OPEN: remove noise
            mask = apply_morphology(mask, cv2.MORPH_OPEN, 3, morph_iterations)

        # Expand/contract mask
        if expand_mask != 0:
            mask = expand_mask(mask, expand_mask)

        # Apply blur
        if blur_radius > 0:
            mask = feather_mask(mask, blur_radius)

        # Apply threshold
        if threshold != 0.5:
            threshold_value = int(threshold * 255)
            _, mask = cv2.threshold(mask, threshold_value, 255, cv2.THRESH_BINARY)

        # Create preview
        preview_np = create_preview(img_np, mask, color=(100, 150, 255))

        # Calculate confidence (percentage of image covered)
        coverage = (mask > 127).sum() / (mask.shape[0] * mask.shape[1]) * 100
        method_info = f"Method: {method_used} | Coverage: {coverage:.1f}%"

        # Convert back to tensors
        mask_tensor = mask_to_tensor(mask)
        preview_tensor = numpy_to_tensor(preview_np)

        return (mask_tensor, preview_tensor, method_info)


# ============================================================================
# NODE 2: HairDetectorAdvanced
# ============================================================================

class HairDetectorAdvanced:
    """Advanced hair detection with multiple mask outputs and filtering"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "sensitivity": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.1}),
                "exclude_dark": ("BOOLEAN", {"default": False}),
                "exclude_bright": ("BOOLEAN", {"default": True}),
                "min_area": ("INT", {"default": 1000, "min": 0, "max": 10000, "step": 100}),
                "detect_flyaways": ("BOOLEAN", {"default": True}),
                "feather": ("INT", {"default": 10, "min": 0, "max": 50, "step": 1}),
            },
            "optional": {
                "face_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("MASK", "MASK", "MASK", "MASK", "IMAGE")
    RETURN_NAMES = ("hair_mask", "hair_tight", "hair_expanded", "flyaway_mask", "preview")
    FUNCTION = "detect_hair_advanced"
    CATEGORY = "image/hair"

    def detect_hair_advanced(self, image, sensitivity, exclude_dark, exclude_bright, min_area, detect_flyaways, feather, face_mask=None):
        # Convert tensor to numpy
        img_np = tensor_to_numpy(image)

        # Detect hair using combined method
        mask = detect_hair_combined(img_np, "auto", sensitivity)

        # Exclude face region if provided
        if face_mask is not None:
            face_mask_np = tensor_to_mask(face_mask)
            face_mask_np = cv2.resize(face_mask_np, (mask.shape[1], mask.shape[0]))
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(face_mask_np))

        # Exclude dark regions
        if exclude_dark:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            _, dark_mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
            mask = cv2.bitwise_and(mask, dark_mask)

        # Exclude bright regions (highlights/reflections)
        if exclude_bright:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            _, bright_mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY_INV)
            mask = cv2.bitwise_and(mask, bright_mask)

        # Remove small regions
        if min_area > 0:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filtered_mask = np.zeros_like(mask)
            for contour in contours:
                if cv2.contourArea(contour) >= min_area:
                    cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
            mask = filtered_mask

        # Create tight mask (eroded)
        hair_tight = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2)

        # Create expanded mask (dilated)
        hair_expanded = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)

        # Detect flyaways (difference between expanded and tight)
        if detect_flyaways:
            flyaway_mask = cv2.subtract(hair_expanded, hair_tight)
        else:
            flyaway_mask = np.zeros_like(mask)

        # Apply feathering to main mask
        if feather > 0:
            mask = feather_mask(mask, feather)

        # Create preview
        preview_np = create_preview(img_np, mask, color=(100, 150, 255))

        # Convert back to tensors
        mask_tensor = mask_to_tensor(mask)
        tight_tensor = mask_to_tensor(hair_tight)
        expanded_tensor = mask_to_tensor(hair_expanded)
        flyaway_tensor = mask_to_tensor(flyaway_mask)
        preview_tensor = numpy_to_tensor(preview_np)

        return (mask_tensor, tight_tensor, expanded_tensor, flyaway_tensor, preview_tensor)


# ============================================================================
# NODE 3: HairMaskRefiner
# ============================================================================

class HairMaskRefiner:
    """Post-process hair masks with specialized refinements"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "fill_holes": ("BOOLEAN", {"default": True}),
                "remove_small": ("INT", {"default": 500, "min": 0, "max": 5000, "step": 100}),
                "feather": ("INT", {"default": 5, "min": 0, "max": 50, "step": 1}),
                "expand": ("INT", {"default": 0, "min": -50, "max": 50, "step": 1}),
                "connect_nearby": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("refined_mask",)
    FUNCTION = "refine_mask"
    CATEGORY = "image/hair"

    def refine_mask(self, mask, fill_holes, remove_small, feather, expand, connect_nearby):
        # Convert tensor to numpy
        mask_np = tensor_to_mask(mask)

        # Fill holes
        if fill_holes:
            mask_np = apply_morphology(mask_np, cv2.MORPH_CLOSE, 9, 3)

        # Connect nearby regions
        if connect_nearby:
            mask_np = apply_morphology(mask_np, cv2.MORPH_CLOSE, 15, 2)

        # Remove small regions
        if remove_small > 0:
            contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filtered_mask = np.zeros_like(mask_np)
            for contour in contours:
                if cv2.contourArea(contour) >= remove_small:
                    cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
            mask_np = filtered_mask

        # Expand/contract
        if expand != 0:
            mask_np = expand_mask(mask_np, expand)

        # Feather edges
        if feather > 0:
            mask_np = feather_mask(mask_np, feather)

        # Convert back to tensor
        refined_tensor = mask_to_tensor(mask_np)

        return (refined_tensor,)


# ============================================================================
# NODE 4: HairDetailEnhancer
# ============================================================================

class HairDetailEnhancer:
    """Apply enhancement specifically to hair regions using mask"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "strand_definition": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.1}),
                "shine_enhancement": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.1}),
                "texture_detail": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.1}),
                "color_vibrancy": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.1}),
                "depth_enhancement": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.1}),
                "blend_mode": (["normal", "luminosity", "overlay"], {"default": "normal"}),
                "feather_edges": ("INT", {"default": 10, "min": 0, "max": 50, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("enhanced_image",)
    FUNCTION = "enhance_hair"
    CATEGORY = "image/hair"

    def enhance_hair(self, image, mask, strand_definition, shine_enhancement, texture_detail,
                     color_vibrancy, depth_enhancement, blend_mode, feather_edges):
        # Convert tensors to numpy
        img_np = tensor_to_numpy(image)
        mask_np = tensor_to_mask(mask)

        # Resize mask to match image
        if mask_np.shape[:2] != img_np.shape[:2]:
            mask_np = cv2.resize(mask_np, (img_np.shape[1], img_np.shape[0]))

        # Feather mask edges
        if feather_edges > 0:
            mask_np = feather_mask(mask_np, feather_edges)

        # Create mask for blending (3 channels)
        mask_3ch = cv2.cvtColor(mask_np, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0

        # Start with original image
        enhanced = img_np.copy()

        # 1. Strand Definition (multi-scale unsharp masking)
        if strand_definition > 0:
            blurred = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
            sharpened = cv2.addWeighted(enhanced, 1.0 + strand_definition, blurred, -strand_definition, 0)
            enhanced = sharpened

        # 2. Shine Enhancement (highlight boosting)
        if shine_enhancement > 0:
            # Convert to LAB
            lab = cv2.cvtColor(enhanced, cv2.COLOR_RGB2LAB).astype(np.float32)
            l, a, b = cv2.split(lab)

            # Boost highlights in L channel
            l_enhanced = l + (l - 128) * shine_enhancement * 0.5
            l_enhanced = np.clip(l_enhanced, 0, 255)

            # Merge back
            lab_enhanced = cv2.merge([l_enhanced.astype(np.uint8), a.astype(np.uint8), b.astype(np.uint8)])
            enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

        # 3. Texture Detail (bilateral filter + sharpening)
        if texture_detail > 0:
            # Preserve edges while enhancing texture
            bilateral = cv2.bilateralFilter(enhanced, 9, 75, 75)
            detail = cv2.addWeighted(enhanced, 1.0 + texture_detail * 0.5, bilateral, -texture_detail * 0.5, 0)
            enhanced = detail

        # 4. Color Vibrancy (saturation adjustment)
        if color_vibrancy > 0:
            hsv = cv2.cvtColor(enhanced, cv2.COLOR_RGB2HSV).astype(np.float32)
            h, s, v = cv2.split(hsv)

            # Boost saturation
            s_enhanced = s * (1.0 + color_vibrancy * 0.5)
            s_enhanced = np.clip(s_enhanced, 0, 255)

            # Merge back
            hsv_enhanced = cv2.merge([h.astype(np.uint8), s_enhanced.astype(np.uint8), v.astype(np.uint8)])
            enhanced = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)

        # 5. Depth Enhancement (local contrast)
        if depth_enhancement > 0:
            # CLAHE on luminosity
            lab = cv2.cvtColor(enhanced, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=2.0 * depth_enhancement, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l)

            lab_enhanced = cv2.merge([l_enhanced, a, b])
            enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

        # Apply blend mode
        if blend_mode == "luminosity":
            # Blend only luminosity
            enhanced_lab = cv2.cvtColor(enhanced, cv2.COLOR_RGB2LAB)
            original_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)

            l_e, a_e, b_e = cv2.split(enhanced_lab)
            l_o, a_o, b_o = cv2.split(original_lab)

            # Use enhanced luminosity with original color
            result_lab = cv2.merge([l_e, a_o, b_o])
            result = cv2.cvtColor(result_lab, cv2.COLOR_LAB2RGB)
        elif blend_mode == "overlay":
            # Overlay blend
            enhanced_f = enhanced.astype(np.float32) / 255.0
            original_f = img_np.astype(np.float32) / 255.0

            overlay = np.where(
                original_f < 0.5,
                2 * original_f * enhanced_f,
                1 - 2 * (1 - original_f) * (1 - enhanced_f)
            )
            result = (overlay * 255).astype(np.uint8)
        else:
            result = enhanced

        # Blend with original using mask
        final = (img_np * (1.0 - mask_3ch) + result * mask_3ch).astype(np.uint8)

        # Convert back to tensor
        final_tensor = numpy_to_tensor(final)

        return (final_tensor,)


# ============================================================================
# NODE 5: HairColorAnalyzer
# ============================================================================

class HairColorAnalyzer:
    """Analyze dominant hair colors in detected regions"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "num_colors": ("INT", {"default": 3, "min": 1, "max": 5, "step": 1}),
                "exclude_extremes": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING", "IMAGE", "MASK")
    RETURN_NAMES = ("color_info", "palette_image", "dominant_color_mask")
    FUNCTION = "analyze_colors"
    CATEGORY = "image/hair"

    def analyze_colors(self, image, mask, num_colors, exclude_extremes):
        # Convert tensors to numpy
        img_np = tensor_to_numpy(image)
        mask_np = tensor_to_mask(mask)

        # Resize mask to match image
        if mask_np.shape[:2] != img_np.shape[:2]:
            mask_np = cv2.resize(mask_np, (img_np.shape[1], img_np.shape[0]))

        # Extract hair pixels
        hair_pixels = img_np[mask_np > 127]

        if len(hair_pixels) == 0:
            # No hair detected
            color_info = json.dumps({"error": "No hair pixels detected"})
            palette = np.zeros((100, 300, 3), dtype=np.uint8)
            dominant_mask = np.zeros_like(mask_np)
            return (color_info, numpy_to_tensor(palette), mask_to_tensor(dominant_mask))

        # Exclude extremes if requested
        if exclude_extremes:
            gray_vals = cv2.cvtColor(hair_pixels.reshape(1, -1, 3), cv2.COLOR_RGB2GRAY).flatten()
            valid_idx = (gray_vals > 20) & (gray_vals < 235)
            hair_pixels = hair_pixels[valid_idx]

        if len(hair_pixels) < 10:
            color_info = json.dumps({"error": "Not enough valid hair pixels"})
            palette = np.zeros((100, 300, 3), dtype=np.uint8)
            dominant_mask = np.zeros_like(mask_np)
            return (color_info, numpy_to_tensor(palette), mask_to_tensor(dominant_mask))

        # K-means clustering
        try:
            from sklearn.cluster import KMeans

            # Reshape for k-means
            pixels = hair_pixels.reshape(-1, 3).astype(np.float32)

            # Run k-means
            kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10)
            kmeans.fit(pixels)

            # Get cluster centers and labels
            centers = kmeans.cluster_centers_.astype(int)
            labels = kmeans.labels_

            # Calculate percentages
            unique, counts = np.unique(labels, return_counts=True)
            percentages = (counts / len(labels)) * 100

            # Sort by percentage
            sorted_idx = np.argsort(percentages)[::-1]
            centers = centers[sorted_idx]
            percentages = percentages[sorted_idx]

            # Map colors to names
            color_names = []
            for center in centers:
                color_name = self._rgb_to_color_name(center)
                color_names.append(color_name)

            # Create color info JSON
            color_data = {
                "num_colors": num_colors,
                "colors": []
            }

            for i, (center, pct, name) in enumerate(zip(centers, percentages, color_names)):
                color_data["colors"].append({
                    "rank": i + 1,
                    "name": name,
                    "rgb": center.tolist(),
                    "percentage": float(pct)
                })

            color_info = json.dumps(color_data, indent=2)

            # Create palette visualization
            palette = self._create_palette(centers, percentages)

            # Create dominant color mask
            dominant_color = centers[0]
            dominant_mask = self._create_dominant_mask(img_np, mask_np, dominant_color)

        except ImportError:
            # sklearn not available, use simple method
            # Just get the mean color
            mean_color = hair_pixels.mean(axis=0).astype(int)
            color_name = self._rgb_to_color_name(mean_color)

            color_data = {
                "num_colors": 1,
                "colors": [{
                    "rank": 1,
                    "name": color_name,
                    "rgb": mean_color.tolist(),
                    "percentage": 100.0
                }],
                "note": "sklearn not available, showing average color only"
            }

            color_info = json.dumps(color_data, indent=2)
            palette = self._create_palette([mean_color], [100.0])
            dominant_mask = mask_np.copy()

        # Convert to tensors
        palette_tensor = numpy_to_tensor(palette)
        dominant_mask_tensor = mask_to_tensor(dominant_mask)

        return (color_info, palette_tensor, dominant_mask_tensor)

    def _rgb_to_color_name(self, rgb):
        """Map RGB color to hair color name"""
        # Convert to HSV for easier color identification
        rgb_pixel = np.uint8([[rgb]])
        hsv = cv2.cvtColor(rgb_pixel, cv2.COLOR_RGB2HSV)[0][0]
        h, s, v = hsv

        # Classify based on HSV
        if v < 50:
            return "black"
        elif v > 200 and s < 30:
            return "white/silver"
        elif s < 50 and 50 <= v <= 200:
            return "gray"
        elif 20 <= h <= 35 and v > 120:
            return "blonde"
        elif 0 <= h <= 20 and s > 30:
            return "brown/red"
        elif h > 170 or h < 10:
            return "red"
        else:
            return "brown"

    def _create_palette(self, colors, percentages):
        """Create visual color palette"""
        width = 300
        height = 100
        palette = np.zeros((height, width, 3), dtype=np.uint8)

        x_offset = 0
        for color, pct in zip(colors, percentages):
            bar_width = int(width * (pct / 100))
            palette[:, x_offset:x_offset + bar_width] = color
            x_offset += bar_width

        return palette

    def _create_dominant_mask(self, image, mask, dominant_color, threshold=50):
        """Create mask for dominant color region"""
        # Calculate color distance
        diff = np.linalg.norm(image - dominant_color, axis=2)

        # Threshold
        dominant_mask = ((diff < threshold) & (mask > 127)).astype(np.uint8) * 255

        return dominant_mask


# ============================================================================
# NODE 6: HairRegionPrompt
# ============================================================================

class HairRegionPrompt:
    """Combine hair mask with prompt for regional conditioning"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "hair_mask": ("MASK",),
                "hair_prompt": ("STRING", {"default": "detailed hair, fine strands, natural texture", "multiline": True}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1}),
                "feather": ("INT", {"default": 10, "min": 0, "max": 50, "step": 1}),
                "set_area_to_bounds": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "apply_regional_prompt"
    CATEGORY = "conditioning"

    def apply_regional_prompt(self, conditioning, hair_mask, hair_prompt, strength, feather, set_area_to_bounds):
        # Convert mask to numpy
        mask_np = tensor_to_mask(hair_mask)

        # Apply feathering
        if feather > 0:
            mask_np = feather_mask(mask_np, feather)

        # Convert back to tensor (normalized to [0, 1])
        mask_tensor = torch.from_numpy(mask_np.astype(np.float32) / 255.0)

        # Add batch dimension if needed
        if len(mask_tensor.shape) == 2:
            mask_tensor = mask_tensor.unsqueeze(0)

        # Clone conditioning
        c = []
        for t in conditioning:
            n = [t[0], t[1].copy()]
            c.append(n)

        # Apply mask to conditioning
        for i in range(len(c)):
            # Set mask in conditioning dict
            c[i][1]["mask"] = mask_tensor
            c[i][1]["set_area_to_bounds"] = set_area_to_bounds

            # Apply strength by modifying the conditioning tensor
            if strength != 1.0:
                c[i][0] = c[i][0] * strength

        return (c,)


# ============================================================================
# NODE REGISTRATION
# ============================================================================

NODE_CLASS_MAPPINGS = {
    "HairDetector": HairDetector,
    "HairDetectorAdvanced": HairDetectorAdvanced,
    "HairMaskRefiner": HairMaskRefiner,
    "HairDetailEnhancer": HairDetailEnhancer,
    "HairColorAnalyzer": HairColorAnalyzer,
    "HairRegionPrompt": HairRegionPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HairDetector": "Hair Detector",
    "HairDetectorAdvanced": "Hair Detector (Advanced)",
    "HairMaskRefiner": "Hair Mask Refiner",
    "HairDetailEnhancer": "Hair Detail Enhancer",
    "HairColorAnalyzer": "Hair Color Analyzer",
    "HairRegionPrompt": "Hair Region Prompt",
}
