# AstroStack Development Plan

## Project Overview
AstroStack là phần mềm xử lý ảnh thiên văn với AI Agent tự động hóa workflow, hybrid Python/C architecture và CUDA acceleration cho RTX 5060.

## Timeline: 12 Weeks to v1.0

### Phase 1: Foundation (Weeks 1-2)
**Status**: 🟡 In Progress  
**Goal**: Setup build system và port core algorithms

#### Week 1
- [x] Project planning completed
- [ ] CMake build system (build-engineer)
- [ ] Algorithm analysis (algorithm-analyzer)
- [ ] Document mathematical formulas
- [ ] Test harness setup

#### Week 2
- [ ] Port statistics.c to C
- [ ] Implement CUDA kernels for statistics
- [ ] Create pybind11 bindings
- [ ] Unit tests matching Siril output
- [ ] Performance benchmarks

**Deliverables**:
- `src/native/CMakeLists.txt`
- `src/native/src/statistics.c`
- `src/native/src/cuda/statistics.cu`
- `src/native/python_bindings/astrostack_native.cpp`
- `docs/algorithms/statistics_formulas.md`

### Phase 2: Advanced Algorithms (Weeks 3-4)
**Status**: ⚪ Not Started  
**Goal**: Port quality, registration, stacking

#### Tasks
- [ ] Port quality.c và PSF.c
- [ ] Port registration methods
- [ ] Enhanced stacking algorithms
- [ ] CUDA acceleration
- [ ] Integration tests

**Deliverables**:
- Native C/CUDA implementations
- Python bindings
- Test suite

### Phase 3: AI Infrastructure (Weeks 5-6)
**Status**: ⚪ Not Started  
**Goal**: Build AI agent và model management

#### Tasks
- [ ] ModelManager implementation
- [ ] AI Agent Controller
- [ ] Workflow planner
- [ ] TensorRT/ONNX integration
- [ ] Denoising module

**Deliverables**:
- AI framework
- Model registry
- Example models

### Phase 4: GUI Development (Weeks 7-9)
**Status**: ⚪ Not Started  
**Goal**: Complete PySide6 interface

#### Tasks
- [ ] Main window
- [ ] Image viewer (OpenGL)
- [ ] Dock panels
- [ ] Dialogs
- [ ] Signal/slot connections

**Deliverables**:
- Complete GUI application

### Phase 5: Integration & Testing (Weeks 10-11)
**Status**: ⚪ Not Started  
**Goal**: End-to-end workflow testing

### Phase 6: Polish & Documentation (Week 12)
**Status**: ⚪ Not Started  
**Goal**: Production-ready release

## Current Team
- **Lead**: Project coordination, architecture
- **build-engineer**: CMake build system setup
- **algorithm-analyzer**: Siril algorithm analysis

## Key Technologies
- **Languages**: Python 3.10+, C/C++17, CUDA 12.x
- **GUI**: PySide6
- **AI**: ONNX Runtime, TensorRT, llama.cpp
- **Libraries**: NumPy, CuPy, Astropy, OpenCV, GSL

## Hardware Target
- **Primary**: RTX 5060 (8GB VRAM, SM 8.9)
- **Minimum**: RTX 2060 (6GB VRAM)

## Success Metrics
- [ ] Native algorithms match Siril within 1%
- [ ] 4K stacking <5min (100 frames)
- [ ] AI denoising <30s per 4K image
- [ ] GPU utilization >80%
- [ ] Test coverage >85%

## Documentation
- [Algorithms](algorithms/): Mathematical formulas and specifications
- [Architecture](architecture.md): System design
- [Build](../src/native/README.md): Build instructions
- [API](api/): Python API reference

---
**Last Updated**: 2026-10-26  
**Current Phase**: Phase 1
