from typing import List, Union, Tuple, Optional

from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import ImageInput
from transformers.processing_utils import ImagesKwargs, ProcessingKwargs, ProcessorMixin, Unpack, VideosKwargs
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
from transformers.video_utils import VideoInput
from transformers.tokenization_utils_base import PaddingStrategy
from transformers import AutoConfig

import einops
from copy import deepcopy
from PIL import Image
import io
import os
import math
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import signal
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.filters.hp_filter import hpfilter


class Qwen2_5_VLVideosProcessorKwargs(VideosKwargs, total=False):
    fps: Union[List[float], float]


class Qwen2_5_VLImagesKwargs(ImagesKwargs):
    min_pixels: Optional[int]
    max_pixels: Optional[int]
    patch_size: Optional[int]
    temporal_patch_size: Optional[int]
    merge_size: Optional[int]


class Qwen2_5_VLProcessorKwargs(ProcessingKwargs, total=False):
    images_kwargs: Qwen2_5_VLImagesKwargs
    videos_kwargs: Qwen2_5_VLVideosProcessorKwargs
    _defaults = {
        "text_kwargs": {
            "padding": False,
        },
        "videos_kwargs": {"fps": 2.0},
    }


def time_series_to_lineplot_image(x_enc, save_dir=None, fig_size=(1, 1), fig_dpi=224, line_color='blue'):
    """
    将时间序列转换为线图并保存到本地，返回PIL图像
    """
    B, seq_len, nvars = x_enc.shape
    images = []
    
    for b in range(B):
        batch_images = []
        for v in range(nvars):
            # 创建图形和坐标轴
            fig, ax = plt.subplots(figsize=fig_size, dpi=fig_dpi)
            
            # 绘制线图
            time_series = x_enc[b, :, v]
            ax.plot(time_series, color=line_color, linewidth=1.5)
            
            # 设置坐标轴范围
            ax.set_xlim(0, seq_len - 1)
            margin = 0.
            if time_series.min() == time_series.max():
                margin = 0.01
            ax.set_ylim(time_series.min() - margin, time_series.max() + margin)
            
            # 移除所有边框、刻度、标签等
            ax.axis('off')
            ax.set_frame_on(False)
            fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
            
            # 保存到本地文件
            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                filename = os.path.join(save_dir, f"lineplot_b{b}_v{v}.png")
                fig.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=fig_dpi)
                pil_img = Image.open(filename).convert('RGB')
            else:
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, dpi=fig_dpi)
                buf.seek(0)
                pil_img = Image.open(buf).convert('RGB')
                buf.close()
            batch_images.append(pil_img)
            
            # 关闭图形释放内存
            plt.close(fig)
        
        images.append(batch_images)
    
    return images

def time_series_to_heatmapplot_image(x_enc, segment=False, save_dir=None, fig_size=(1, 1), fig_dpi=224, colormap='inferno'):
    """
    将时间序列转换为热力图并保存到本地，返回PIL图像
    """
    B, seq_len, nvars = x_enc.shape
    images = []
    
    # 创建颜色映射
    if isinstance(colormap, str):
        cmap = plt.get_cmap(colormap)
    else:
        cmap = colormap
    
    for b in range(B):
        batch_images = []
        for v in range(nvars):
            # 创建图形和坐标轴
            fig, ax = plt.subplots(figsize=fig_size, dpi=fig_dpi)
            
            # 获取时间序列数据
            time_series = x_enc[b, :, v]
            
            if segment:
                # 重塑为2D矩阵
                periodicity = math.ceil(math.sqrt(seq_len))
                pad_left = periodicity - seq_len % periodicity if seq_len % periodicity != 0 else 0
                
                # 填充并重塑
                time_series_pad = np.pad(time_series, (pad_left, 0), mode='edge')
                matrix = time_series_pad.reshape(-1, periodicity)
            else:
                matrix = time_series.reshape(1, -1)
                
            # 归一化到[0,1]范围
            matrix_norm = (matrix - matrix.min()) / (matrix.max() - matrix.min() + 1e-20)
            
            # 绘制热力图
            im = ax.imshow(matrix_norm, aspect='auto', cmap=cmap, interpolation='nearest')
            
            # 移除所有边框、刻度、标签等
            ax.axis('off')
            ax.set_frame_on(False)
            fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
            
            # 保存到本地文件
            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                filename = os.path.join(save_dir, f"heatmap_b{b}_v{v}.png")
                fig.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=fig_dpi)
                pil_img = Image.open(filename).convert('RGB')
            else:
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, dpi=fig_dpi)
                buf.seek(0)
                pil_img = Image.open(buf).convert('RGB')
                buf.close()
            batch_images.append(pil_img)
            
            # 关闭图形释放内存
            plt.close(fig)
        
        images.append(batch_images)
    
    return images

class TS2ImageManager:
    
    def __init__(self, image_style, fig_size=(1, 1), fig_dpi=224, save_dir=None, color_style="rgb"):
        
        self.image_style = image_style
        self.color_style = color_style
        self.fig_size = fig_size
        self.fig_dpi = fig_dpi
        self.save_dir = save_dir
        if save_dir is not None:
            self.save_dir = os.path.join(save_dir, self.image_style)
        
        assert self.image_style in [
            "heatmap_sqrt", "heatmap_long", "line_sqrt", "line_long"
        ]
        assert self.color_style in ["rgb", "l"]
        
    def plot(self, ts, fig_size=None, fig_dpi=None):
        
        if self.image_style.endswith("_long"):
            assert fig_size is not None and fig_dpi is not None
        else:
            # assert fig_size is None and fig_dpi is None
            fig_size, fig_dpi = self.fig_size, self.fig_dpi
            
        assert len(ts.shape) == 3
        B, L, C = ts.shape
        if self.image_style == "heatmap_sqrt":
            ts_images = time_series_to_heatmapplot_image(ts, segment=True, save_dir=self.save_dir, fig_size=fig_size, fig_dpi=fig_dpi)
        elif self.image_style == "heatmap_long":
            ts_images = time_series_to_heatmapplot_image(ts, segment=False, save_dir=self.save_dir, fig_size=fig_size, fig_dpi=fig_dpi)
        elif self.image_style.startswith("line"):
            ts_images = time_series_to_lineplot_image(ts, save_dir=self.save_dir, fig_size=fig_size, fig_dpi=fig_dpi)
        
        return ts_images
    
    def get_size(self, fig_size=None, fig_dpi=None):

        if self.image_style.endswith("_long"):
            assert fig_size is not None and fig_dpi is not None
        else:
            # assert fig_size is None and fig_dpi is None
            fig_size, fig_dpi = self.fig_size, self.fig_dpi
        h, w = fig_size[1] * fig_dpi, fig_size[0] * fig_dpi
        assert h < w
        
        return (h, w)       


def adaptive_decomp(ts_array, decomp_type="stl"):
    
    if decomp_type == "stl":
        x = torch.tensor(ts_array, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)  # (1, L, 1)
        L = x.shape[1]
        kernel_size = _adaptive_kernel_size(L)
        trend = _extract_trend(x, kernel_size)
        detrended = x - trend
        seasonal = _adaptive_seasonal_extraction(detrended, ts_array)
        noise = detrended - seasonal
        # trend, seasonal, noise = trend.cpu(), seasonal.cpu(), noise.cpu()
        
        # 返回numpy数组，保持原始长度
        return trend.squeeze().numpy(), seasonal.squeeze().numpy(), noise.squeeze().numpy()
    
    elif decomp_type == "amp":
        
        # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        x = torch.tensor(ts_array, dtype=torch.float32)
        L = x.shape[0]
        
        fft_coeffs = torch.fft.rfft(x)
        magnitudes = torch.abs(fft_coeffs)
        sorted_mag, sorted_indices = torch.sort(magnitudes[1:], descending=True)
        sorted_indices = sorted_indices + 1
        sorted_indices = torch.cat([torch.tensor([0]), sorted_indices])
        
        total_energy = torch.sum(magnitudes ** 2)
        cumulative_energy = torch.cumsum(magnitudes[sorted_indices] ** 2, dim=0)
        energy_ratio = cumulative_energy / total_energy
        core_mask = energy_ratio <= 0.5
        detail_mask = (energy_ratio > 0.5) & (energy_ratio <= 0.8)
        noise_mask = energy_ratio > 0.8
        core_indices = sorted_indices[core_mask]
        detail_indices = sorted_indices[detail_mask]
        noise_indices = sorted_indices[noise_mask]
        
        def reconstruct_component(indices):
            coeffs = torch.zeros_like(fft_coeffs)
            coeffs[indices] = fft_coeffs[indices]
            return torch.fft.irfft(coeffs, n=L).cpu()
        
        core_component = reconstruct_component(core_indices)
        detail_component = reconstruct_component(detail_indices)
        noise_component = reconstruct_component(noise_indices)
        
        return core_component.numpy(), detail_component.numpy(), noise_component.numpy()

    elif decomp_type == "freq":
        # 基于频率从低到高划分的三个频带
        x = torch.tensor(ts_array, dtype=torch.float32)
        L = x.shape[0]
        
        # 计算FFT
        fft_coeffs = torch.fft.rfft(x)
        n_freq = len(fft_coeffs)
        
        # 按照频率索引划分三个部分
        # 低频部分 (0-33%)
        low_freq_end = max(1, n_freq // 3)  # 至少包含DC分量
        # 中频部分 (33%-66%)
        mid_freq_start = low_freq_end
        mid_freq_end = 2 * n_freq // 3
        # 高频部分 (66%-100%)
        high_freq_start = mid_freq_end
        
        def reconstruct_freq_band(start_idx, end_idx):
            coeffs = torch.zeros_like(fft_coeffs)
            coeffs[start_idx:end_idx] = fft_coeffs[start_idx:end_idx]
            return torch.fft.irfft(coeffs, n=L)
        
        # 重构三个频带
        low_freq_component = reconstruct_freq_band(0, low_freq_end)  # 低频
        mid_freq_component = reconstruct_freq_band(mid_freq_start, mid_freq_end)  # 中频  
        high_freq_component = reconstruct_freq_band(high_freq_start, n_freq)  # 高频
        
        return (low_freq_component.numpy(), 
                mid_freq_component.numpy(), 
                high_freq_component.numpy())        

def _adaptive_kernel_size(L):
    """自适应选择趋势提取的核大小"""
    if L < 50:
        kernel_size = max(5, L // 5)  # 短序列用较小的窗口
    elif L < 200:
        kernel_size = L // 10  # 中等序列
    else:
        kernel_size = min(101, L // 20)  # 长序列但限制最大窗口
    
    # 确保是奇数
    kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return kernel_size

def _extract_trend(x, kernel_size):
    """提取趋势分量"""
    padding = (kernel_size - 1) // 2
    
    # 使用反射填充处理边界
    x_padded = F.pad(x, (0, 0, padding, padding), mode='replicate')
    
    # 平均池化提取趋势
    trend = F.avg_pool1d(
        x_padded.transpose(1, 2), 
        kernel_size=kernel_size, 
        stride=1, 
        padding=0
    ).transpose(1, 2)
    
    return trend

def _adaptive_seasonal_extraction(detrended, original_ts):
    """自适应季节性分量提取"""
    detrended_np = detrended.squeeze().numpy()
    L = len(detrended_np)
    
    # 计算FFT
    fft_values = np.fft.rfft(detrended_np)
    freqs = np.fft.rfftfreq(L)
    
    # 计算功率谱
    power_spectrum = np.abs(fft_values) ** 2
    
    # 找到显著的频率峰值
    significant_freqs = _find_significant_frequencies(power_spectrum, freqs, L)
    
    if len(significant_freqs) == 0:
        # 没有显著季节性，返回0
        raise ValueError
        return torch.zeros_like(detrended)
    
    # 创建只包含显著频率的FFT
    filtered_fft = np.zeros_like(fft_values, dtype=complex)
    for freq_idx in significant_freqs:
        filtered_fft[freq_idx] = fft_values[freq_idx]
    
    # 逆FFT得到季节性分量
    seasonal_np = np.fft.irfft(filtered_fft, n=L)
    
    # 确保季节性分量均值为0
    seasonal_np = seasonal_np - np.mean(seasonal_np)
    
    return torch.tensor(seasonal_np, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)

def _find_significant_frequencies(power_spectrum, freqs, L):
    cut_len = len(power_spectrum) // 2
    power_for_selection = power_spectrum[1:cut_len+1]
    
    if len(power_for_selection) == 0:
        return []
    
    # 方法1：选择功率谱前K%的频率
    k_percent = 40
    num_to_select = max(1, len(power_for_selection) * k_percent // 100)
    
    # 按功率排序，选择最强的几个频率
    sorted_indices = np.argsort(power_for_selection)[::-1]  # 降序
    significant_indices = sorted_indices[:num_to_select]
    
    # 映射回原始索引（考虑跳过的直流分量）
    significant_indices = significant_indices + 1
    
    return significant_indices


def patching_time_series(ts, patch_size, scale, mean, add_patch_stat=False): 
    
    ts = ts.squeeze()
    L = ts.shape[0]
    
    # left padding from L->L'
    remainder = L % patch_size
    padding_length = 0
    if remainder != 0:
        padding_length = patch_size - remainder
        padding_values = np.repeat(ts[0], padding_length)
        padded_ts = np.concatenate([padding_values, ts])
    else:
        padded_ts = ts
    
    # patching from L' to (num_patches, patch_size)
    num_patches = len(padded_ts) // patch_size
    tokenized_ts = padded_ts.reshape(num_patches, patch_size)
    
    if add_patch_stat:
        # num_step_list = [patch_size - padding_length] + (num_patches - 1) * [patch_size]
        # cumsum_num_step = torch.cumsum(torch.tensor([0] + num_step_list), dim=0)
        # assert sum(num_step_list) == L and len(cumsum_num_step) == num_patches + 1
        # patch_stat = [(f"Timestep {cumsum_num_step[p_idx]}-{cumsum_num_step[p_idx + 1] - 1}:", 
        #             f"|min,mean,max={p.min():.2f},{p.mean():.2f},{p.max():.2f}") 
        #             for p_idx, p in enumerate(tokenized_ts)]
        num_step_list = np.array([patch_size - padding_length] + (num_patches - 1) * [patch_size])
        cumsum_num_step = np.cumsum(np.concatenate([np.array([0]), num_step_list]))
        patches_array = tokenized_ts
        min_vals = np.min(patches_array, axis=1)
        mean_vals = np.mean(patches_array, axis=1)
        max_vals = np.max(patches_array, axis=1)
        patch_stat = [
            (f"Timestep {int(cumsum_num_step[p_idx])}-{int(cumsum_num_step[p_idx + 1] - 1)}:", 
            f"|min,mean,max={min_val:.2f},{mean_val:.2f},{max_val:.2f}")
            for p_idx, (min_val, mean_val, max_val) in enumerate(zip(min_vals, mean_vals, max_vals))
        ]
    else:
        patch_stat = None
    
    return tokenized_ts, num_patches, padding_length, patch_stat

def sp_encoding(timeseries, ts_pad_token, align_params, patch_size, eots_token=True, add_img=True, use_patch=True, add_patch_stat=False):

    timeseries = np.array(timeseries)
    mean = np.mean(timeseries)
    scaled_timeseries = timeseries - mean
    scale_factor = 1.0
    if np.any(np.abs(scaled_timeseries) >= 3.0):
        scale_factor = np.max(np.abs(scaled_timeseries)) / 3.0
        scaled_timeseries /= scale_factor
    if use_patch:
        result_timeseries, num_ts_tokens, num_ts_pads, patch_stat = patching_time_series(
            scaled_timeseries, patch_size=patch_size, scale=scale_factor, mean=mean, add_patch_stat=add_patch_stat)
        
    prompt = f"[offset={-mean:.4f}|scaling={scale_factor:.4f}|length={len(timeseries)}|max={max(timeseries):.4f}|min={min(timeseries):.4f}|left={timeseries[0]:.4f}|right={timeseries[-1]:.4f}"
    assert align_params["use_patch"]
    if align_params["use_patch"]:
        prompt += f"|left repeated padding length={num_ts_pads}"
    endo_prompt = prompt + "]"
    prompt += f']<ts>{ts_pad_token}<ts/>' if not align_params["del_ts"] else ']'
    if add_img and not align_params["del_img"]:
        prompt += f" and its visualized image: <|vision_start|><|image_pad|><|vision_end|>"

    return scaled_timeseries, result_timeseries, prompt, {"offset": float(-mean), "scale_factor": float(scale_factor)}, num_ts_tokens, num_ts_pads, patch_stat, endo_prompt

class Qwen2_5_VL_TSProcessor(ProcessorMixin):
    
    attributes = ["image_processor", "tokenizer"]
    valid_kwargs = ["chat_template"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        self.image_token = "<|image_pad|>" if not hasattr(tokenizer, "image_token") else tokenizer.image_token
        self.ts_token = "<|ts_pad|>"
        self.query_text_token = "<|query_prompt|>"
        self.image_token_id = (
            tokenizer.image_token_id
            if getattr(tokenizer, "image_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.image_token)
        )
        self.ts_token_id = (
            tokenizer.ts_token_id
            if getattr(tokenizer, "ts_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.ts_token)
        )
        self.ts2img_manager = None
        self.ts_patch_size = None
        self.img_token_size = None
        self.use_preprocess = True
        self.img_patch_size = None
        self.align_params = None
        self.use_bf16 = False
        
        super().__init__(image_processor, tokenizer, chat_template=chat_template)
        
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):

        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
        if hasattr(config, 'ts_img'):
            processor.ts2img_manager = TS2ImageManager(
                config.ts_img["plot_style"], (config.ts_img["fig_h"], config.ts_img["fig_w"]), config.ts_img["fig_dpi"])
            processor.use_preprocess = config.ts_img["preprocess"]
        if hasattr(config, 'ts'):
            processor.ts_patch_size = config.ts["patch_size"]
        if hasattr(config, 'vision_config'):
            processor.img_token_size = config.vision_config.spatial_merge_size * config.vision_config.spatial_patch_size * config.ts_img["dpi_factor"]
            processor.img_patch_size = config.vision_config.spatial_patch_size
        if hasattr(config, 'align'):
            processor.align_params = config.align
        assert hasattr(config, "torch_dtype")
        processor.use_bf16 = (config.torch_dtype == "bfloat16" or config.torch_dtype == torch.bfloat16)
        
        return processor

    def __call__(
        self,
        text: Union[str, List[str]],
        timeseries: Optional[List[List[np.ndarray]]] = None,
        padding: Union[bool, str, PaddingStrategy] = False,
        padding_side: str = 'left',
        vllm_flag: bool = False,
        tokenize: bool = True, 
        only_query: bool = False, 
        **kwargs,
    ) -> BatchFeature:

        # output_kwargs = self._merge_kwargs(
        #     Qwen2_5_VLProcessorKwargs,
        #     tokenizer_init_kwargs=self.tokenizer.init_kwargs,
        #     **kwargs,
        # )
        inference_flag = tokenize and self.tokenizer is not None
        output_kwargs = {'text_kwargs': {'padding': False, 'padding_side': 'right'}, 'images_kwargs': {}, 'audio_kwargs': {}, 'videos_kwargs': {'fps': 2.0}, 'common_kwargs': {}}
        
        if type(text) == str:
            text = [text]
        if timeseries is None:
            timeseries = []
            
        USE_DECOMP = "d&p" in self.align_params["attn_mode"] and not self.align_params["d&p_param"]["no_img"] and "feat" not in self.align_params["decomp_type"] and self.align_params["decomp_type"] != "gen" and self.align_params["decomp_type"] != "none"
        reconstructed_prompts = []
        assert not vllm_flag
        encoded_ts_arrays = []
        for_img_ts_arrays = []
        encoded_ts_img_list = []
        ts_thw = []
        ts_pad_cnt = []
        total_ts_cnt = 0
        batch_ts_cnt = []
        patch_stat_list = []
        prefix_prompt = self.query_text_token * self.align_params["num_tokens"] + ". "
        ts_stat_text_list = []
        
        for idx, prompt in enumerate(text):
            last_ts_cnt = total_ts_cnt
            prompt_segments = prompt.split("<ts><ts/>")
            total_ts_cnt = total_ts_cnt + len(prompt_segments) - 1
            if only_query:
                if idx % 2 == 0:
                    batch_ts_cnt.append(len(prompt_segments) - 1)
                    if self.align_params["add_prompt"]:
                        prompt_segments[0] = prefix_prompt + prompt_segments[0]
                else:
                    assert len(prompt_segments) - 1 == 0
            else:
                batch_ts_cnt.append(len(prompt_segments) - 1)
                if self.align_params["add_prompt"]:
                    prompt_segments[0] = prefix_prompt + prompt_segments[0]
            reconstructed_prompt = prompt_segments[0]
            for i, ts in enumerate(timeseries[last_ts_cnt:total_ts_cnt]):
                scaled_ts, encoded_ts, ts_prompt, _, num_ts_tokens, num_ts_pads, patch_stat, endo_prompt = sp_encoding(
                    ts, self.ts_token, self.align_params, use_patch=True, patch_size=self.ts_patch_size, 
                    add_patch_stat=self.align_params["cl_param"]["stat"])
                encoded_ts_arrays.append(encoded_ts)
                for_img_ts_arrays.append(encoded_ts)
                ts_thw.append(num_ts_tokens)
                ts_pad_cnt.append(num_ts_pads)
                patch_stat_list.append(patch_stat)
                ts_stat_text_list.append(endo_prompt)
                
                if self.use_preprocess or inference_flag:
                    ts_image = self.ts2img_manager.plot(encoded_ts.reshape(1, -1, 1), fig_size=(num_ts_tokens, 1), fig_dpi=self.img_token_size)[0][0]
                else:
                    ts_image = self.ts2img_manager.get_size(fig_size=(num_ts_tokens, 1), fig_dpi=self.img_token_size)
                encoded_ts_img_list.append(ts_image)
                
                reconstructed_prompt += ts_prompt + prompt_segments[i + 1]
            reconstructed_prompts.append(reconstructed_prompt)
        if len(timeseries) != len(encoded_ts_arrays):
            raise ValueError(
                f"Mismatch between <ts><ts/> placeholders ({total_ts_cnt}) "
                f"and time series ({len(encoded_ts_arrays)})."
            )

        ts_inputs = {}
        if len(encoded_ts_arrays) > 0:
            ts_inputs = {
                "timeseries": torch.from_numpy(np.concatenate(encoded_ts_arrays, axis=0)), 
                "ts_thw": torch.tensor(ts_thw).long(), 
                "ts_pad_cnt": torch.tensor(ts_pad_cnt).long(),
            }
            if not self.use_preprocess and not inference_flag:
                ts_inputs["for_img_ts"] = for_img_ts_arrays
            assert ts_inputs["timeseries"].shape[0] == ts_inputs["ts_thw"].sum().item()
            
            if USE_DECOMP and (self.use_preprocess or inference_flag):
                timeseries_trend, timeseries_season, timeseries_noise = [], [], []
                for encoded_ts_array in encoded_ts_arrays:
                    N, P = encoded_ts_array.shape
                    encoded_ts_array = encoded_ts_array.reshape(-1)
                    
                    # 调用分解函数
                    trend, season, noise = adaptive_decomp(encoded_ts_array, self.align_params["decomp_type"])
                    
                    timeseries_trend.append(trend.reshape(N, P))
                    timeseries_season.append(season.reshape(N, P))
                    timeseries_noise.append(noise.reshape(N, P))
                
                ts_inputs["timeseries_trend"] = torch.from_numpy(np.concatenate(timeseries_trend, axis=0))
                ts_inputs["timeseries_season"] = torch.from_numpy(np.concatenate(timeseries_season, axis=0))
                ts_inputs["timeseries_noise"] = torch.from_numpy(np.concatenate(timeseries_noise, axis=0))
            else:
                ts_inputs["timeseries_trend"] = None
                ts_inputs["timeseries_season"] = None
                ts_inputs["timeseries_noise"] = None

        image_inputs = {}
        images = encoded_ts_img_list
        if len(images) > 0:
            if self.use_preprocess or inference_flag:
                image_inputs = self.image_processor(images=images, **output_kwargs["images_kwargs"]) 
                # pixel_values Shape: num_tokens(num_h_patches*num_h_patches*num_w_patches) of B samples, 3*temporal_ps*(spatial_ps**2)
                image_grid_thw = image_inputs["image_grid_thw"] # B, num_h_patches=1, num_h_patches, num_w_patches
            else:
                image_grid_thw = torch.tensor([
                    [1, img_size[0] // self.img_patch_size, img_size[1] // self.img_patch_size] for img_size in images])
                
        naive_text = deepcopy(reconstructed_prompts)
        query_text = [t.replace("<|vision_end|>", "<ts/>").split("<ts/>")[-1] for t in naive_text]
        if only_query:
            naive_text = [t for i, t in enumerate(naive_text) if i % 2 == 0]
            query_text = [t for i, t in enumerate(query_text) if i % 2 == 0]
        text = reconstructed_prompts.copy()  # below lines change text in-place
        if len(images) > 0 and not self.align_params["del_img"]:
            merge_length = self.image_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.image_token in text[i]:
                    num_image_tokens = image_grid_thw[index].prod() // merge_length
                    if self.align_params["attn_align"] and self.align_params["attn_mode"].startswith("text") and not self.align_params["disable_text_guide"] and not self.align_params["prepend_param"]["no_img"]:
                        num_image_prep_tokens = self.align_params["num_tokens"]
                        if self.align_params["prepend_param"]["use_special_token"]:
                            replace_tokens = "<summary>" + "<|placeholder|>" * num_image_prep_tokens + "<summary/>" + \
                                "<|vision_start|>" + "<|placeholder|>" * num_image_tokens + "<|vision_end|>"
                            text[i] = text[i].replace(f"<|vision_start|>{self.image_token}<|vision_end|>", replace_tokens, 1)
                        else:
                            replace_tokens = "<|placeholder|>" * (num_image_tokens + num_image_prep_tokens)
                            text[i] = text[i].replace(self.image_token, replace_tokens, 1)
                    else:
                        replace_tokens = "<|placeholder|>" * num_image_tokens
                        text[i] = text[i].replace(self.image_token, replace_tokens, 1)
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.image_token)
        text = text.copy()
        if len(encoded_ts_arrays) > 0 and not self.align_params["del_ts"]:
            index = 0
            for i in range(len(text)):                
                while self.ts_token in text[i]:
                    num_ts_tokens = ts_thw[index]
                    if self.align_params["attn_align"] and self.align_params["attn_mode"].startswith("text") and not self.align_params["disable_text_guide"] and not self.align_params["prepend_param"]["no_ts"]:
                        num_ts_prep_tokens = self.align_params["num_tokens"]
                        if self.align_params["prepend_param"]["use_special_token"]:
                            replace_tokens = "<summary>" + "<|placeholder|>" * num_ts_prep_tokens + "<summary/>" + \
                                "<ts>" + "<|placeholder|>" * num_ts_tokens + "<ts/>"
                            text[i] = text[i].replace(f"<ts>{self.ts_token}<ts/>", replace_tokens, 1)
                        else:
                            replace_tokens = "<|placeholder|>" * (num_ts_tokens + num_ts_prep_tokens)
                            text[i] = text[i].replace(self.ts_token, replace_tokens, 1)
                    else:
                        replace_tokens = "<|placeholder|>" * num_ts_tokens
                        text[i] = text[i].replace(self.ts_token, replace_tokens, 1)
                    assert not self.align_params["add_patch_stat"]
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.ts_token)

        return_tensors = output_kwargs["text_kwargs"].pop("return_tensors", None)
        
        query_text_ids = self.tokenizer(query_text, padding=False, padding_side="right")["input_ids"]
        # naive_text_ids = self.tokenizer(naive_text, padding=False, padding_side="right")["input_ids"]
        ts_stat_text_ids = self.tokenizer(ts_stat_text_list, padding=False, padding_side="right")["input_ids"]
        extra_query_text_inputs = {"query_input_ids": torch.tensor(sum(query_text_ids, [])).long(), "query_thw": torch.tensor([len(l) for l in query_text_ids]).long(), 
                                #    "naive_input_ids": torch.tensor(sum(naive_text_ids, [])).long(), "naive_thw": torch.tensor([len(l) for l in naive_text_ids]).long(),
                                   "ts_stat_input_ids": torch.tensor(sum(ts_stat_text_ids, [])).long(), "ts_stat_thw": torch.tensor([len(l) for l in ts_stat_text_ids]).long(),
                                   "batch_ts_cnt": torch.tensor(batch_ts_cnt).long()}
        if self.align_params["cl_param"]["stat"]:
            patch_stat_text_ids = sum([self.tokenizer(patch_stat_l, padding=False, padding_side="right")["input_ids"] for patch_stat_l in patch_stat_list], [])
            extra_query_text_inputs.update({"patch_stat_input_ids": torch.tensor(sum(patch_stat_text_ids, [])).long(), 
                                            "patch_stat_thw": torch.tensor([len(l) for l in patch_stat_text_ids]).long()})
        
        if inference_flag:
            text_inputs = self.tokenizer(text, padding=padding, padding_side=padding_side, **kwargs)
            self._check_special_mm_tokens(text, text_inputs, modalities=["image"])
            image_inputs.pixel_values = image_inputs.pixel_values.half() if not self.use_bf16 else image_inputs.pixel_values.bfloat16()
            ts_inputs["timeseries"] = ts_inputs["timeseries"].half() if not self.use_bf16 else ts_inputs["timeseries"].bfloat16()
            if USE_DECOMP:
                ts_inputs["timeseries_trend"] = ts_inputs["timeseries_trend"].half() if not self.use_bf16 else ts_inputs["timeseries_trend"].bfloat16()
                ts_inputs["timeseries_season"] = ts_inputs["timeseries_season"].half() if not self.use_bf16 else ts_inputs["timeseries_season"].bfloat16()
                ts_inputs["timeseries_noise"] = ts_inputs["timeseries_noise"].half() if not self.use_bf16 else ts_inputs["timeseries_noise"].bfloat16()
            # return BatchFeature(data={**text_inputs, **image_inputs, **ts_inputs}, tensor_type=return_tensors)
            return BatchFeature(data={**text_inputs, **image_inputs, **ts_inputs, **extra_query_text_inputs})
        else:
            text_inputs = {"text": text, "others": {**image_inputs, **ts_inputs, **extra_query_text_inputs}}
            # return BatchFeature(data=text_inputs, tensor_type=return_tensors)
            return BatchFeature(data=text_inputs)

    def encode_ts_modal_info(self, batch_ts_modal_info, timeseries):
        
        USE_DECOMP = "d&p" in self.align_params["attn_mode"] and not self.align_params["d&p_param"]["no_img"] and "feat" not in self.align_params["decomp_type"] and self.align_params["decomp_type"] != "gen" and self.align_params["decomp_type"] != "none"
        
        if self.use_preprocess:
            ts_modal_info_keys = list(batch_ts_modal_info[0].keys())
            ts_modal_info_dict = {k: [] for k in ts_modal_info_keys}
            for ts_modal_info_item in batch_ts_modal_info:
                for k, v in ts_modal_info_item.items():
                    ts_modal_info_dict[k].append(torch.tensor(v))
            ts_modal_info_dict = {k: torch.cat(v, dim=0) for k, v in ts_modal_info_dict.items()}
        else:
            encoded_ts_img_list = []
            timeseries_trend, timeseries_season, timeseries_noise = [], [], []
            for ts_modal_info_item in batch_ts_modal_info:
                for idx, encoded_ts in enumerate(ts_modal_info_item["for_img_ts"]):
                    num_ts_tokens = ts_modal_info_item["ts_thw"][idx]
                    ts_image = self.ts2img_manager.plot(np.array(encoded_ts).reshape(1, -1, 1), fig_size=(num_ts_tokens, 1), fig_dpi=self.img_token_size)[0][0]
                    encoded_ts_img_list.append(ts_image)
                    if USE_DECOMP:
                        encoded_ts = np.array(encoded_ts)
                        N, P = encoded_ts.shape
                        encoded_ts_array = encoded_ts.reshape(-1)
                        trend, season, noise = adaptive_decomp(encoded_ts_array, self.align_params["decomp_type"])
                        timeseries_trend.append(trend.reshape(N, P))
                        timeseries_season.append(season.reshape(N, P))
                        timeseries_noise.append(noise.reshape(N, P))
            image_inputs = self.image_processor(images=encoded_ts_img_list) 
            
            ts_modal_info_keys = ["timeseries", "ts_pad_cnt", "ts_thw", "query_input_ids", "query_thw", 
                                  "ts_stat_input_ids", "ts_stat_thw", "patch_stat_input_ids", "patch_stat_thw", 
                                  "batch_ts_cnt"]
            ts_modal_info_dict = {k: [] for k in ts_modal_info_keys}
            for ts_modal_info_item in batch_ts_modal_info:
                for k, v in ts_modal_info_item.items():
                    if k in ts_modal_info_keys:
                        ts_modal_info_dict[k].append(torch.tensor(v))
            ts_modal_info_dict = {k: torch.cat(v, dim=0) if len(v) > 0 else None for k, v in ts_modal_info_dict.items()}
            
            ts_modal_info_dict["image_grid_thw"] = image_inputs.image_grid_thw
            ts_modal_info_dict["pixel_values"] = image_inputs.pixel_values
            if USE_DECOMP:
                ts_modal_info_dict["timeseries_trend"] = torch.from_numpy(np.concatenate(timeseries_trend, axis=0))
                ts_modal_info_dict["timeseries_season"] = torch.from_numpy(np.concatenate(timeseries_season, axis=0))
                ts_modal_info_dict["timeseries_noise"] = torch.from_numpy(np.concatenate(timeseries_noise, axis=0))
                assert ts_modal_info_dict["timeseries_trend"].shape == ts_modal_info_dict["timeseries"].shape
            else:
                ts_modal_info_dict["timeseries_trend"] = None
                ts_modal_info_dict["timeseries_season"] = None
                ts_modal_info_dict["timeseries_noise"] = None
        
        if USE_DECOMP:
            return {
                "image_grid_thw": ts_modal_info_dict["image_grid_thw"].long(),
                "pixel_values": ts_modal_info_dict["pixel_values"].half() if not self.use_bf16 else ts_modal_info_dict["pixel_values"].bfloat16(),
                "timeseries": ts_modal_info_dict["timeseries"].half() if not self.use_bf16 else ts_modal_info_dict["timeseries"].bfloat16(),
                "timeseries_trend": ts_modal_info_dict["timeseries_trend"].half() if not self.use_bf16 else ts_modal_info_dict["timeseries_trend"].bfloat16(),
                "timeseries_season": ts_modal_info_dict["timeseries_season"].half() if not self.use_bf16 else ts_modal_info_dict["timeseries_season"].bfloat16(),
                "timeseries_noise": ts_modal_info_dict["timeseries_noise"].half() if not self.use_bf16 else ts_modal_info_dict["timeseries_noise"].bfloat16(),
                "ts_pad_cnt": ts_modal_info_dict["ts_pad_cnt"].long(),
                "ts_thw": ts_modal_info_dict["ts_thw"].long(),
                "query_input_ids": ts_modal_info_dict["query_input_ids"].long(),
                "query_thw": ts_modal_info_dict["query_thw"].long(),
                "ts_stat_input_ids": ts_modal_info_dict["ts_stat_input_ids"].long(),
                "ts_stat_thw": ts_modal_info_dict["ts_stat_thw"].long(),
                "patch_stat_input_ids": ts_modal_info_dict["patch_stat_input_ids"].long() if ts_modal_info_dict["patch_stat_input_ids"] is not None else None,
                "patch_stat_thw": ts_modal_info_dict["patch_stat_thw"].long() if ts_modal_info_dict["patch_stat_thw"] is not None else None,
                "batch_ts_cnt": ts_modal_info_dict["batch_ts_cnt"].long()
            }
        else:
            return {
                "image_grid_thw": ts_modal_info_dict["image_grid_thw"].long(),
                "pixel_values": ts_modal_info_dict["pixel_values"].half() if not self.use_bf16 else ts_modal_info_dict["pixel_values"].bfloat16(),
                "timeseries": ts_modal_info_dict["timeseries"].half() if not self.use_bf16 else ts_modal_info_dict["timeseries"].bfloat16(),
                "ts_pad_cnt": ts_modal_info_dict["ts_pad_cnt"].long(),
                "ts_thw": ts_modal_info_dict["ts_thw"].long(),
                "query_input_ids": ts_modal_info_dict["query_input_ids"].long(),
                "query_thw": ts_modal_info_dict["query_thw"].long(),
                "ts_stat_input_ids": ts_modal_info_dict["ts_stat_input_ids"].long(),
                "ts_stat_thw": ts_modal_info_dict["ts_stat_thw"].long(),
                "patch_stat_input_ids": ts_modal_info_dict["patch_stat_input_ids"].long() if ts_modal_info_dict["patch_stat_input_ids"] is not None else None,
                "patch_stat_thw": ts_modal_info_dict["patch_stat_thw"].long() if ts_modal_info_dict["patch_stat_thw"] is not None else None,
                "batch_ts_cnt": ts_modal_info_dict["batch_ts_cnt"].long()
            }
    
    def batch_decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to Qwen2TokenizerFast's [`~PreTrainedTokenizer.batch_decode`]. Please
        refer to the docstring of this method for more information.
        """
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to Qwen2TokenizerFast's [`~PreTrainedTokenizer.decode`]. Please refer to
        the docstring of this method for more information.
        """
        return self.tokenizer.decode(*args, **kwargs)

    def post_process_image_text_to_text(
        self, generated_outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False, **kwargs
    ):
        """
        Post-process the output of the model to decode the text.

        Args:
            generated_outputs (`torch.Tensor` or `np.ndarray`):
                The output of the model `generate` function. The output is expected to be a tensor of shape `(batch_size, sequence_length)`
                or `(sequence_length,)`.
            skip_special_tokens (`bool`, *optional*, defaults to `True`):
                Whether or not to remove special tokens in the output. Argument passed to the tokenizer's `batch_decode` method.
            clean_up_tokenization_spaces (`bool`, *optional*, defaults to `False`):
                Whether or not to clean up the tokenization spaces. Argument passed to the tokenizer's `batch_decode` method.
            **kwargs:
                Additional arguments to be passed to the tokenizer's `batch_decode method`.

        Returns:
            `List[str]`: The decoded text.
        """
        return self.tokenizer.batch_decode(
            generated_outputs,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        image_processor_input_names = self.image_processor.model_input_names
        names_from_processor = list(dict.fromkeys(tokenizer_input_names + image_processor_input_names))
        return names_from_processor + ["second_per_grid_ts"]

