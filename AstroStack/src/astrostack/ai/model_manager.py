"""
Model Manager for AstroStack AI

Handles model discovery, download, loading, and selection.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum


logger = logging.getLogger(__name__)


class ModelTask(Enum):
    """AI model tasks"""
    DENOISING = "denoising"
    ENHANCEMENT = "enhancement"
    SUPER_RESOLUTION = "super_resolution"


class ModelFramework(Enum):
    """Supported ML frameworks"""
    ONNX = "onnx"
    TENSORRT = "tensorrt"
    PYTORCH = "pytorch"


@dataclass
class AIModel:
    """Model metadata and configuration"""
    id: str
    name: str
    task: ModelTask
    framework: ModelFramework
    file: str
    url: Optional[str] = None
    version: str = "1.0"
    input_channels: int = 3
    tile_size: int = 512
    overlap: int = 64
    precision: str = "fp32"  # fp32, fp16, int8
    use_cases: List[str] = None
    quality_score: float = 7.5
    
    def __post_init__(self):
        if self.use_cases is None:
            self.use_cases = []


class ModelRegistry:
    """Registry for available models"""
    
    DEFAULT_MODELS = [
        {
            "id": "nafnet-astro-v1",
            "name": "NAFNet Astronomy Denoiser",
            "task": "denoising",
            "framework": "onnx",
            "file": "nafnet_astro.onnx",
            "url": "https://huggingface.co/astro-models/nafnet-astro/resolve/main/model.onnx",
            "input_channels": 3,
            "tile_size": 512,
            "overlap": 64,
            "precision": "fp16",
            "use_cases": ["light_pollution", "high_iso"],
            "quality_score": 8.5
        },
        {
            "id": "scunet-real-v1",
            "name": "SCUNet Real Denoising",
            "task": "denoising",
            "framework": "onnx",
            "file": "scunet_real.onnx",
            "url": "https://huggingface.co/astro-models/scunet-real/resolve/main/model.onnx",
            "input_channels": 3,
            "tile_size": 256,
            "overlap": 32,
            "precision": "fp32",
            "use_cases": ["general"],
            "quality_score": 7.8
        }
    ]
    
    def __init__(self, registry_path: Optional[Path] = None):
        """
        Initialize model registry
        
        Args:
            registry_path: Path to registry JSON file
        """
        self.registry_path = registry_path or Path(__file__).parent.parent / "models" / "registry.json"
        self.models: Dict[str, AIModel] = {}
        self._load_registry()
    
    def _load_registry(self):
        """Load models from registry file or use defaults"""
        if self.registry_path.exists():
            try:
                with open(self.registry_path) as f:
                    data = json.load(f)
                    for model_data in data.get("models", []):
                        model = self._parse_model(model_data)
                        self.models[model.id] = model
                logger.info(f"Loaded {len(self.models)} models from {self.registry_path}")
            except Exception as e:
                logger.error(f"Failed to load registry: {e}, using defaults")
                self._use_defaults()
        else:
            self._use_defaults()
    
    def _use_defaults(self):
        """Load default models"""
        for model_data in self.DEFAULT_MODELS:
            model = self._parse_model(model_data)
            self.models[model.id] = model
        logger.info(f"Loaded {len(self.models)} default models")
    
    def _parse_model(self, data: Dict) -> AIModel:
        """Parse model from dict"""
        return AIModel(
            id=data["id"],
            name=data["name"],
            task=ModelTask(data["task"]),
            framework=ModelFramework(data["framework"]),
            file=data["file"],
            url=data.get("url"),
            version=data.get("version", "1.0"),
            input_channels=data.get("input_channels", 3),
            tile_size=data.get("tile_size", 512),
            overlap=data.get("overlap", 64),
            precision=data.get("precision", "fp32"),
            use_cases=data.get("use_cases", []),
            quality_score=data.get("quality_score", 7.5)
        )
    
    def get_models_for_task(self, task: ModelTask) -> List[AIModel]:
        """Get all models for a task"""
        return [m for m in self.models.values() if m.task == task]
    
    def get_best_model(self, task: ModelTask) -> Optional[AIModel]:
        """Get best quality model for task"""
        models = self.get_models_for_task(task)
        if not models:
            return None
        return max(models, key=lambda m: m.quality_score)


class ModelManager:
    """Manages model lifecycle (discovery, download, loading)"""
    
    def __init__(self, models_dir: Optional[Path] = None):
        """
        Initialize model manager
        
        Args:
            models_dir: Directory to store models
        """
        self.models_dir = models_dir or Path(__file__).parent.parent / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.registry = ModelRegistry()
        self.loaded_models: Dict[str, Any] = {}
    
    def select_model(self, task: ModelTask, 
                     use_case: Optional[str] = None) -> Optional[AIModel]:
        """
        Select best model for task and use case
        
        Args:
            task: Model task
            use_case: Specific use case (optional)
            
        Returns:
            Selected AIModel or None
        """
        models = self.registry.get_models_for_task(task)
        
        if not models:
            logger.warning(f"No models found for task {task}")
            return None
        
        # Filter by use case if provided
        if use_case:
            filtered = [m for m in models if use_case in m.use_cases]
            if filtered:
                models = filtered
        
        # Return best quality
        return max(models, key=lambda m: m.quality_score)
    
    def model_exists(self, model_id: str) -> bool:
        """Check if model file exists locally"""
        if model_id not in self.registry.models:
            return False
        
        model = self.registry.models[model_id]
        model_path = self.models_dir / model.file
        return model_path.exists()
    
    def get_model_path(self, model_id: str) -> Path:
        """Get path to model file"""
        if model_id not in self.registry.models:
            raise ValueError(f"Unknown model: {model_id}")
        
        model = self.registry.models[model_id]
        return self.models_dir / model.file
    
    def download_model(self, model_id: str) -> bool:
        """
        Download model from HuggingFace
        
        Args:
            model_id: Model identifier
            
        Returns:
            True if successful
        """
        if model_id not in self.registry.models:
            logger.error(f"Unknown model: {model_id}")
            return False
        
        model = self.registry.models[model_id]
        
        # Check if already exists
        model_path = self.get_model_path(model_id)
        if model_path.exists():
            logger.info(f"Model already exists: {model_path}")
            return True
        
        if not model.url:
            logger.error(f"No download URL for model: {model_id}")
            return False
        
        logger.info(f"Downloading {model.name} from {model.url}...")
        
        try:
            import urllib.request
            model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(model.url, model_path)
            logger.info(f"Downloaded to {model_path}")
            return True
        except Exception as e:
            logger.error(f"Download failed: {e}")
            return False
    
    def load_model(self, model_id: str) -> Optional[Any]:
        """
        Load model into memory
        
        Args:
            model_id: Model identifier
            
        Returns:
            Loaded model object or None
        """
        if model_id in self.loaded_models:
            return self.loaded_models[model_id]
        
        if not self.model_exists(model_id):
            logger.info(f"Downloading missing model: {model_id}")
            if not self.download_model(model_id):
                return None
        
        model_info = self.registry.models[model_id]
        model_path = self.get_model_path(model_id)
        
        try:
            if model_info.framework == ModelFramework.ONNX:
                import onnxruntime
                session = onnxruntime.InferenceSession(str(model_path))
                self.loaded_models[model_id] = {"type": "onnx", "session": session}
                logger.info(f"Loaded ONNX model: {model_id}")
                return session
            
            elif model_info.framework == ModelFramework.TENSORRT:
                # TensorRT loading would go here
                logger.warning("TensorRT support not yet implemented")
                return None
            
            else:
                logger.error(f"Unsupported framework: {model_info.framework}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to load model {model_id}: {e}")
            return None
    
    def list_available_models(self) -> List[Dict[str, Any]]:
        """List all available models"""
        return [
            {
                "id": m.id,
                "name": m.name,
                "task": m.task.value,
                "framework": m.framework.value,
                "quality": m.quality_score,
                "exists": self.model_exists(m.id)
            }
            for m in self.registry.models.values()
        ]
