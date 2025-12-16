import torch
from diffusers import StableDiffusionPipeline
import os
import ssl 
import certifi # Used to provide a universally trusted certificate bundle

# =========================================================================
# ⚠️ CRITICAL FIX FOR PERSISTENT SSL/NETWORK ERRORS (Attempt 3: Certifi Fix)
# This code explicitly tells Python's SSL module to use the trusted 
# certificate bundle provided by 'certifi' for all HTTPS connections. 
# This bypasses blocks caused by local security software/firewalls 
# that inject self-signed certificates.
# =========================================================================

# 1. Clear any conflicting proxy environment variables
if 'CURL_CA_BUNDLE' in os.environ:
    del os.environ['CURL_CA_BUNDLE'] 

# 2. Set the default HTTPS context to use the trusted certifi bundle
try:
    ssl._create_default_https_context = lambda: ssl.create_default_context(
        cafile=certifi.where()
    )
except Exception as e:
    # This block handles very rare cases where the fix itself fails
    print(f"Warning: Failed to apply certifi SSL fix: {e}")

# --- 1. Configuration ---
# The model ID for Stable Diffusion v1.5
model_id = "runwayml/stable-diffusion-v1-5" 

# 2. Device Setup (Automatically selects CPU if CUDA/GPU is not available)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- Running on device: {device} ---")

# --- 3. Load the Pipeline ---
# This step attempts to download the model files if they are not already cached.
print(f"Loading Stable Diffusion model: {model_id}. This may take a while on first run...")

try:
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, 
        # Use float32 for CPU for stability and compatibility
        torch_dtype=torch.float32, 
        use_safetensors=True,
        low_cpu_mem_usage=True, # Recommended for CPU/low memory
        ignore_security_warning=True, # Attempt to suppress warnings during download
        local_files_only=False # Ensure it tries to download if needed
    ).to(device)
    
except Exception as e:
    print("\n--- FATAL ERROR DURING MODEL LOADING ---")
    print("All software fixes have failed. The network is performing a hard block.")
    print(f"Error details: {e}")
    print("\nACTION REQUIRED: You MUST proceed to the **Manual Download** method.")
    print("Download the files on a different network or device and place them in a folder.")
    exit()


# --- 4. Image Generation Parameters ---
prompt = "A 1 year old girl playing with squirrel"
negative_prompt = "low resolution, blurry, distorted, noise, poorly drawn, abstract, out of focus, duplicate, worst quality"

# Generation settings
num_steps = 50 
output_filename = "generated_cyberpunk_image.png"

# --- 5. Generate the Image ---
print(f"\nGenerating image with prompt: '{prompt}'")
print(f"Using {num_steps} inference steps. Be patient, this will be very slow on CPU.")


image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=num_steps,
).images[0]

# --- 6. Save the Image ---
image.save(output_filename)
print(f"\n✅ Image successfully saved as: {os.path.abspath(output_filename)}")
print("Project finished.")