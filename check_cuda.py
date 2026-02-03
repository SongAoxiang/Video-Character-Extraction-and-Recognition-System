import os
import sys
import subprocess

def check_cuda():
    print("--- CUDA Diagnostic Script ---")
    
    # 1. Check PATH
    print("\n[1] Checking PATH for CUDA/cuDNN...")
    path_dirs = os.environ.get('PATH', '').split(os.pathsep)
    cuda_found = False
    for d in path_dirs:
        if 'CUDA' in d.upper() and 'bin' in d.lower():
            print(f"Found CUDA related path: {d}")
            cuda_found = True
    if not cuda_found:
        print("No CUDA 'bin' directories found in PATH.")

    # 2. Check for critical DLLs
    critical_dlls = [
        "cudart64_110.dll", 
        "cublas64_11.dll", 
        "cudnn64_8.dll", 
        "zlibwapi.dll"
    ]
    print("\n[2] Searching for critical DLLs in PATH...")
    for dll in critical_dlls:
        found = False
        for d in path_dirs:
            if os.path.exists(os.path.join(d, dll)):
                print(f"SUCCESS: Found {dll} in {d}")
                found = True
                break
        if not found:
            print(f"MISSING: {dll} not found in any PATH directory.")

    # 3. Check ONNX Runtime
    print("\n[3] Checking ONNX Runtime...")
    try:
        import onnxruntime as ort
        print(f"ONNX Runtime version: {ort.__version__}")
        print(f"Available providers: {ort.get_available_providers()}")
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            print("SUCCESS: CUDAExecutionProvider is available!")
        else:
            print("FAILURE: CUDAExecutionProvider is NOT available.")
    except Exception as e:
        print(f"Error checking ONNX Runtime: {e}")

    # 4. Check NVIDIA-SMI
    print("\n[4] Checking NVIDIA Driver...")
    try:
        output = subprocess.check_output("nvidia-smi", shell=True).decode()
        print("nvidia-smi output found.")
    except:
        print("nvidia-smi failed. Is NVIDIA driver installed?")

if __name__ == "__main__":
    check_cuda()
