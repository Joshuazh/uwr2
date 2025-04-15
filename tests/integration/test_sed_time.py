import uwr
import pytest
from unittest import mock
import json
import numpy as np

class TestCoreFunctions:
    # 测试夹具配置
    @pytest.fixture
    def sample_model(self):
        return uwr.powerlaw(f0=uwr.v("test_f0"), alpha=uwr.v("test_alpha"))
    
    @pytest.fixture
    def sample_data(self):
        return uwr.load("GRB221009A_hand/dataset_GRB221009A_hand")
    
    

    def test_vas_transfer_flow(self, sample_model):
        """测试参数传递工作流"""
        data=uwr.load()

        minuit = uwr.fitters.get_minuit(
            uwr.cost_likelihood(sample_model, None))
        
        # 初始参数设置
        minuit.values["test_f0"] = 10
        uwr.vas_transfer(minuit, sample_model)
        assert sample_model.test_f0.value == 10

    @mock.patch('IPython.display.display')
    def test_display_in_notebook(self, mock_display, sample_model):
        """测试Jupyter环境显示功能"""
        uwr.display(sample_model)
        mock_display.assert_called_once()