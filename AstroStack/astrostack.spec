# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = []
binaries = [('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cublas/bin/cublas64_12.dll', 'nvidia/cublas/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cublas/bin/cublasLt64_12.dll', 'nvidia/cublas/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cublas/bin/nvblas64_12.dll', 'nvidia/cublas/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cuda_nvrtc/bin/nvrtc-builtins64_129.dll', 'nvidia/cuda_nvrtc/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.alt.dll', 'nvidia/cuda_nvrtc/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll', 'nvidia/cuda_nvrtc/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cuda_runtime/bin/cudart64_12.dll', 'nvidia/cuda_runtime/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cufft/bin/cufft64_11.dll', 'nvidia/cufft/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cufft/bin/cufftw64_11.dll', 'nvidia/cufft/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/curand/bin/curand64_10.dll', 'nvidia/curand/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cusolver/bin/cusolver64_11.dll', 'nvidia/cusolver/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cusolver/bin/cusolverMg64_11.dll', 'nvidia/cusolver/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/cusparse/bin/cusparse64_12.dll', 'nvidia/cusparse/bin'), ('C:/Users/LENOVO/AppData/Local/Programs/Python/Python310/lib/site-packages/nvidia/nvjitlink/bin/nvJitLink_120_0.dll', 'nvidia/nvjitlink/bin')]
hiddenimports = ['astrostack.gui.main_window', 'graphlib', 'cupy', 'cupy.cuda', 'cupyx', 'cupyx.scipy', 'cupyx.scipy.ndimage', 'cupy.fft', 'cupy._core', 'cupy_backends', 'cupy_backends.cuda', 'cupy_backends.cuda.api', 'PySide6', 'PySide6.QtWidgets', 'PySide6.QtGui', 'PySide6.QtCore', 'PySide6.QtOpenGL', 'astropy', 'astropy.visualization', 'cv2', 'scipy', 'scipy.ndimage', 'scipy.signal', 'skimage', 'skimage.filters', 'numpy', 'astrostack', 'astrostack.gui.main_window', 'astrostack.integration.pipeline', 'astrostack.gpu', 'astrostack.gpu.quality_gpu', 'astrostack.gpu.registration_gpu', 'astrostack.gpu.stacking_gpu']
tmp_ret = collect_all('cupy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('cupyx')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('cupy_backends')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('PySide6')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('astropy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('cv2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('scipy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('skimage')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('numpy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('nvidia')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['D:/tapcode/AstroStack/src/astrostack/gui/main_window.py'],
    pathex=['D:/tapcode/AstroStack/src'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AstroStack',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='AstroStack',
)
