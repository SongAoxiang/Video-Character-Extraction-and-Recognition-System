import os
import sys
import ctypes

def check_cuda_dlls():
    print("正在检查 CUDA 相关 DLL 文件...")
    
    # Common CUDA DLLs required by onnxruntime-gpu
    # Specifically for Error 126: cublasLt64_12.dll is missing
    required_dlls = [
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cudart64_12.dll",
        "cudnn64_8.dll"  # ONNX Runtime usually needs cuDNN 8.x
    ]
    
    # Check PATH environment variable
    paths = os.environ['PATH'].split(';')
    found_dlls = {}
    
    for dll in required_dlls:
        found = False
        for path in paths:
            full_path = os.path.join(path, dll)
            if os.path.exists(full_path):
                found_dlls[dll] = full_path
                found = True
                break
        if not found:
            found_dlls[dll] = "Not Found"

    print("\nDLL 检查结果:")
    all_found = True
    for dll, status in found_dlls.items():
        print(f"  {dll}: {status}")
        if status == "Not Found":
            all_found = False
            
    if not all_found:
        print("\n[严重错误] 缺少必要的 CUDA/cuDNN DLL 文件！")
        print("导致报错 'Error loading ... depends on cublasLt64_12.dll which is missing' 的原因正是如此。")
        print("ONNX Runtime 尝试加载 GPU 模块，但找不到显卡驱动库，所以自动回退到了 CPU 模式。")
    else:
        print("\nDLL 文件似乎都存在。如果仍然报错，可能是版本不匹配。")

if __name__ == "__main__":
    check_cuda_dlls()
