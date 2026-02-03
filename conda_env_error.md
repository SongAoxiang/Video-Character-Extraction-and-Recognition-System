# 1. 移除清华源（报403的）
conda config --remove channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda config --remove channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
conda config --remove channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2

# 2. 清除缓存
conda clean -i

# 3. 创建环境
conda create -n cv_env python=3.11

