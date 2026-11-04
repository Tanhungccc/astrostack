# Phase 2 Kickoff Plan - AstroStack Development

## 📍 Current Status

**Phase 1**: ✅ 100% Complete
- Mathematical algorithms documented
- C/CUDA kernels implemented
- pybind11 bindings created
- Build system fully configured
- GUI framework and AI agent ready

**Build System**: 🔧 Ready for Manual Verification
- All files created and verified structurally
- Requires: Windows + VS 2022 + CUDA 12.x
- User runs: `cmake` → `build` → `test`

---

## 🚀 Phase 2 Options (Choose Your Path)

### **Option A: Build Verification First** ⚙️
**Duration**: 1-2 hours  
**Goal**: Compile and test native module

Steps:
1. Run CMake on Windows (VS 2022 Developer Prompt)
2. Build Release configuration
3. Run C++ test (`test_native_build.exe`)
4. Run Python test (`test_native.py`)
5. Fix any compiler/linker errors

**Deliverable**: Working `astrostack_native.pyd` module

---

### **Option B: Integration & Benchmarking** 📊
**Duration**: 2-3 hours  
**Goal**: Validate algorithms against Siril

Steps:
1. Load sample FITS images from `Eagle nebula/`
2. Run statistics on image data
3. Compare results with Siril
4. Benchmark: CPU vs CUDA vs NumPy performance
5. Verify GPU memory management

**Deliverable**: Benchmark report + validation suite

---

### **Option C: Quality Estimation (PSF Fitting)** 🌟
**Duration**: 3-4 hours  
**Goal**: Implement PSF analysis + image quality scoring

Algorithms:
1. **PSF Fitting**: Moffat / Gaussian model
2. **Star Detection**: Blob detection + centroiding
3. **FWHM Measurement**: Full Width Half Maximum
4. **Quality Score**: Combination of FWHM, background noise, saturation

Reference: Siril `quality.c` (335 lines)

**Deliverable**: `quality_estimation.py` module + tests

---

### **Option D: Registration Algorithms** 🎯
**Duration**: 3-4 hours  
**Goal**: Implement image alignment

Algorithms:
1. **DFT Cross-Correlation**: Fourier-based translation detection
2. **Star-Based Alignment**: Triangle matching for rotation/scale
3. **Distortion Correction**: Polynomial warping

Reference: Siril `registration.c` (~1500 lines)

**Deliverable**: `registration.py` module + tests

---

### **Option E: Advanced Stacking Methods** 📚
**Duration**: 2-3 hours  
**Goal**: Implement rejection and weighting strategies

Methods:
1. **Sigma Rejection**: Outlier removal per-pixel
2. **Median Stacking**: Robust central tendency
3. **Weighted Average**: Quality-based weighting
4. **Drizzle Resampling**: Sub-pixel alignment combination

Reference: Siril `stacking.c` (~800 lines)

**Deliverable**: `advanced_stacking.py` module

---

## 🗺️ Recommended Sequence

### **Fast Track** (Want full feature ASAP)
```
A (Build) → B (Validate) → C (Quality) → D (Registration) → E (Stacking)
```
**Timeline**: 4-5 days of focused work

### **Thorough Track** (Want robust foundation)
```
A (Build) → B (Benchmark) → Write integration tests → C/D/E in parallel
```
**Timeline**: 5-6 days with better test coverage

### **GPU-First Track** (Want CUDA optimization)
```
A (Build) → Implement CUDA kernels for C/D/E → B (Benchmark GPU)
```
**Timeline**: 6-7 days but better performance

---

## 🎯 My Recommendation

**Start with: Option A + Option B**

**Why?**
1. Validates the entire build infrastructure works
2. Confirms CUDA compilation for RTX 5060
3. Gives confidence before implementing new algorithms
4. Provides performance baseline for optimization

**Then proceed to: Option C (Quality Estimation)**

**Why?**
1. Required for intelligent image selection
2. Unlocks AI agent's decision-making capability
3. Provides feedback loop for processing pipeline
4. Foundation for Options D & E

---

## 📊 What You Choose Determines:

| Option | Skills Developed | Time | Complexity | GPU Used |
|--------|-----------------|------|-----------|----------|
| A | Build automation | 1-2h | Low | ✅ Yes |
| B | Benchmarking, validation | 2-3h | Medium | ✅ Yes |
| C | Image analysis, PSF math | 3-4h | Medium-High | ⏳ Later |
| D | Spatial alignment, FFT | 3-4h | High | ✅ Yes |
| E | Statistical stacking | 2-3h | Medium | ✅ Yes |

---

## 💬 What Would You Like to Do?

### **Quick Answer Format:**

**I want to:** [Choose one or more]
- [ ] **A** - Build verification on Windows
- [ ] **B** - Benchmark & validate against Siril
- [ ] **C** - Quality estimation (PSF + FWHM)
- [ ] **D** - Registration (DFT + star alignment)
- [ ] **E** - Advanced stacking methods
- [ ] **All of the above** - Full Phase 2 implementation
- [ ] **Custom** - Something else

**Timeline preference:**
- [ ] Fast (4-5 days, core features)
- [ ] Thorough (5-6 days, with testing)
- [ ] GPU-optimized (6-7 days, best performance)

---

## 🔧 Technical Requirements Check

**For Options A/B/D/E (CUDA):**
- ✅ Windows 10/11
- ✅ Visual Studio 2022
- ✅ CUDA 12.x Toolkit
- ✅ RTX 5060 (or compatible NVIDIA GPU)

**For Option C:**
- ✅ Python + NumPy + SciPy
- ✅ scikit-image (blob detection)
- ✅ (CUDA optional - can do on CPU)

---

## 📚 Codebase Ready

- ✅ **Siril reference**: `siril-master/` available for analysis
- ✅ **Sample data**: `Eagle nebula/` with 475 FITS frames
- ✅ **Python framework**: GUI, AI agent, model manager ready
- ✅ **Build system**: CMake + pybind11 configured

**Everything is set up. Just need your direction!** 🚀

