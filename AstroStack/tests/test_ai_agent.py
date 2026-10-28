"""
Unit tests for AI agent and model manager
"""

import pytest
from pathlib import Path
from astrostack.ai.agent import ImageAnalyzer, WorkflowPlanner, ProcessingStep
from astrostack.ai.model_manager import ModelManager, ModelTask


class TestImageAnalyzer:
    """Test image analysis"""
    
    def test_empty_directory(self):
        """Test analysis of empty directory"""
        analyzer = ImageAnalyzer()
        result = analyzer.analyze_dataset(Path("/tmp"))
        
        assert result["n_files"] == 0
        assert result["has_lights"] is False


class TestWorkflowPlanner:
    """Test workflow generation"""
    
    def test_generate_workflow(self):
        """Test basic workflow generation"""
        planner = WorkflowPlanner()
        
        analysis = {
            "n_files": 10,
            "has_lights": True,
            "has_bias": True,
            "has_dark": False,
            "has_flat": False,
        }
        
        workflow = planner.generate_workflow(analysis)
        
        assert len(workflow.steps) > 0
        assert any(s.step_type == ProcessingStep.CALIBRATION for s in workflow.steps)
        assert any(s.step_type == ProcessingStep.REGISTRATION for s in workflow.steps)


class TestModelManager:
    """Test model management"""
    
    def test_list_models(self):
        """Test listing available models"""
        manager = ModelManager()
        models = manager.list_available_models()
        
        assert len(models) > 0
        assert all("id" in m for m in models)
        assert all("name" in m for m in models)
    
    def test_select_model(self):
        """Test model selection"""
        manager = ModelManager()
        model = manager.select_model(ModelTask.DENOISING)
        
        assert model is not None
        assert model.task == ModelTask.DENOISING


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
