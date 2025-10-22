#!/usr/bin/env python
# coding: utf-8

"""
Dataset-wise Attribution Analysis for AlignedForensics Detector Model
Analyzes images from each subdataset and generates attribution maps
"""

import os
import sys
import yaml
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import random
from tqdm import tqdm
import json
from datetime import datetime

# Captum imports
from captum.attr import IntegratedGradients
from captum.attr import GradientShap
from captum.attr import Occlusion
from captum.attr import NoiseTunnel
from captum.attr import visualization as viz
from captum.attr import Saliency
from captum.attr import DeepLift
from captum.attr import LayerGradCam
from captum.attr import LayerAttribution

# AlignedForensics imports
from torchvision.transforms import CenterCrop, Resize, Compose, InterpolationMode, ToTensor
from utils.processing import make_normalize
from networks import create_architecture, load_weights

# GPU 설정
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")


class DatasetAttributionAnalyzer:
    """데이터셋별 Attribution 분석 클래스"""
    
    def __init__(self, model_name='ours-sync', weights_dir='./weights'):
        """초기화"""
        self.model_name = model_name
        self.weights_dir = weights_dir
        self.model = None
        self.norm_type = None
        self.patch_size = None
        self.transform = None
        self.normalize = None
        
        # 모델 로드
        self._load_model()
        
    def _load_model(self):
        """AlignedForensics detector 모델 로드"""
        # Config 파일 읽기
        with open(os.path.join(self.weights_dir, self.model_name, 'config.yaml')) as fid:
            data = yaml.load(fid, Loader=yaml.FullLoader)
        
        model_path = os.path.join(self.weights_dir, self.model_name, data['weights_file'])
        arch = data['arch']
        self.norm_type = data['norm_type']
        self.patch_size = data.get('patch_size', None)
        
        # patch_size가 None이거나 문제가 있으면 기본값 사용
        if self.patch_size is None:
            print("Warning: patch_size not found in config, using default 224")
            self.patch_size = 224
        
        # 모델 생성 및 weights 로드
        self.model = create_architecture(arch)
        self.model = load_weights(self.model, model_path)
        self.model = self.model.to(device).eval()
        
        print(f"Loaded model: {self.model_name}")
        print(f"Architecture: {arch}")
        print(f"Normalization: {self.norm_type}")
        print(f"Patch size from config: {self.patch_size}")
        
        # Transform 준비
        self._prepare_transforms()
        
    def _prepare_transforms(self):
        """이미지 전처리 파이프라인 생성"""
        transform_list = []
        
        # res50nodown 아키텍처는 일반적으로 더 큰 입력을 처리할 수 있음
        # patch_size가 None이면 기본값 사용
        if self.patch_size is None:
            # res50nodown은 다운샘플링이 없으므로 더 큰 이미지 사용 가능
            default_size = 256  # 또는 512
            print(f"Warning: patch_size is None, using default size {default_size}")
            transform_list.append(Resize((default_size, default_size), interpolation=InterpolationMode.BICUBIC))
            transform_list.append(CenterCrop((default_size, default_size)))
        elif self.patch_size == 'Clip224':
            transform_list.append(Resize(224, interpolation=InterpolationMode.BICUBIC))
            transform_list.append(CenterCrop((224, 224)))
        elif isinstance(self.patch_size, (tuple, list)):
            transform_list.append(Resize(self.patch_size))
            transform_list.append(CenterCrop(self.patch_size))
        elif isinstance(self.patch_size, int):
            transform_list.append(Resize((self.patch_size, self.patch_size)))
            transform_list.append(CenterCrop((self.patch_size, self.patch_size)))
        
        # Transform은 Resize/Crop만 포함
        self.transform = Compose(transform_list) if transform_list else lambda x: x
        
        # ToTensor와 Normalization을 포함하는 전체 파이프라인
        # make_normalize는 ToTensor도 포함하고 있음
        self.normalize = make_normalize(self.norm_type)
        
        print(f"Transform pipeline created with size: {default_size if self.patch_size is None else self.patch_size}")
        
    def load_and_preprocess_image(self, image_path):
        """이미지 로드 및 전처리"""
        try:
            img = Image.open(image_path).convert('RGB')
            
            # Transform 적용 (Resize/Crop만)
            transformed_img = self.transform(img)
            
            # Normalize 적용 (ToTensor + Normalization 포함)
            # normalize는 PIL Image를 받아서 normalized tensor를 반환
            normalized_tensor = self.normalize(transformed_img)
            
            # 시각화를 위해 ToTensor만 적용한 버전도 생성
            to_tensor = ToTensor()
            transformed_img_tensor = to_tensor(transformed_img)
            
            # Batch dimension 추가
            input_tensor = normalized_tensor.unsqueeze(0).to(device)
            
            # 디버깅 정보
            if hasattr(self, '_first_image'):
                pass
            else:
                self._first_image = True
                print(f"Input tensor shape: {input_tensor.shape}")
                print(f"Original image size: {img.size}")
                print(f"Transformed image size: {transformed_img.size if hasattr(transformed_img, 'size') else 'N/A'}")
            
            return img, transformed_img_tensor, input_tensor
            
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            raise
    
    def compute_attributions(self, input_tensor, method='integrated_gradients', **kwargs):
        """Attribution 계산 - 메모리 최적화 버전"""
        
        # Forward pass로 예측값 확인
        with torch.no_grad():
            output = self.model(input_tensor)
            prob = torch.sigmoid(output).item()
            prediction = 1 if prob > 0.5 else 0  # 1: fake, 0: real
        
        # Target은 모델의 출력 (binary classification이므로 target=0)
        target = 0
        
        attributions = None
        
        # 메모리 정리
        torch.cuda.empty_cache()
        
        try:
            if method == 'integrated_gradients':
                ig = IntegratedGradients(self.model)
                # n_steps를 줄여서 메모리 사용량 감소
                attributions = ig.attribute(
                    input_tensor, 
                    target=target, 
                    n_steps=kwargs.get('n_steps', 50),  # 200 -> 50
                    internal_batch_size=1  # 배치 크기 제한
                )
                # print(attributions.shape) # torch.Size([1, 3, 224, 224])

            elif method == 'integrated_gradients_noise':
                ig = IntegratedGradients(self.model)
                noise_tunnel = NoiseTunnel(ig)
                attributions = noise_tunnel.attribute(
                    input_tensor, 
                    nt_samples=kwargs.get('nt_samples', 5),  # 10 -> 5
                    nt_type='smoothgrad',  # smoothgrad_sq -> smoothgrad
                    target=target,
                    n_steps=30  # 스텝 수 감소
                )
                
            elif method == 'layer_grad_cam':
                layer_grad_cam = LayerGradCam(self.model, self.model.layer4[1])
                attributions = layer_grad_cam.attribute(input_tensor, target=target)
                # attributions: (1, 1, 28, 28) -> (1, 3, 224, 224)
                # 1. interpolate to (1, 1, 224, 224) using LayerAttribution.interpolate if available
            
                attributions = LayerAttribution.interpolate(attributions, (224, 224))
                
                # 2. repeat to 3 channels: (1, 1, 224, 224) -> (1, 3, 224, 224)
                attributions = attributions.repeat(1, 3, 1, 1)

                # LayerAttribution.interpolate(attributions)

            elif method == 'gradient_shap':
                gradient_shap = GradientShap(self.model)
                baseline = input_tensor * 0
                attributions = gradient_shap.attribute(
                    input_tensor,
                    n_samples=kwargs.get('n_samples', 25),  # 50 -> 25
                    stdevs=0.0001,
                    baselines=baseline,
                    target=target
                )
                
            elif method == 'saliency':
                saliency = Saliency(self.model)
                attributions = saliency.attribute(input_tensor, target=target)
                
            elif method == 'occlusion':
                occlusion = Occlusion(self.model)
                attributions = occlusion.attribute(
                    input_tensor,
                    strides=kwargs.get('strides', (3, 8, 8)),
                    target=target,
                    sliding_window_shapes=kwargs.get('window_shapes', (3, 15, 15)),
                    baselines=0
                )
                
            elif method == 'deeplift':
                dl = DeepLift(self.model)
                baseline = input_tensor * 0
                attributions = dl.attribute(input_tensor, baseline, target=target)
                
        except torch.cuda.OutOfMemoryError as e:
            print(f"OOM Error with method {method}. Trying with reduced parameters...")
            torch.cuda.empty_cache()
            
            # 더 적은 파라미터로 재시도
            if method == 'integrated_gradients':
                ig = IntegratedGradients(self.model)
                attributions = ig.attribute(
                    input_tensor, 
                    target=target, 
                    n_steps=20,
                    internal_batch_size=1
                )
            elif method == 'gradient_shap':
                # Saliency로 대체
                print(f"Falling back to saliency method due to memory constraints")
                saliency = Saliency(self.model)
                attributions = saliency.attribute(input_tensor, target=target)
            else:
                raise e
        
        # 메모리 정리
        torch.cuda.empty_cache()
        
        return attributions, prob, prediction
    
    def visualize_attributions(self, attributions, transformed_img, original_img, 
                              method_name, save_path=None, title_prefix=""):
        """Attribution 시각화"""
        
        # Custom colormap
        default_cmap = LinearSegmentedColormap.from_list('custom blue', 
                                                         [(0, '#ffffff'),
                                                          (0.25, '#000000'),
                                                          (1, '#000000')], N=256)
        
        # CPU로 이동 및 numpy 변환
        attr_np = attributions.squeeze().cpu().detach().numpy()
        img_np = transformed_img.squeeze().cpu().detach().numpy()
        
        # Transpose for visualization (C, H, W) -> (H, W, C)
        attr_np = np.transpose(attr_np, (1, 2, 0))
        img_np = np.transpose(img_np, (1, 2, 0))
        
        # 시각화
        fig, ax = viz.visualize_image_attr_multiple(
            attr_np,
            img_np,
            ["original_image", "heat_map", "blended_heat_map"],
            ["all", "positive", "positive"], # ["all", "absolute_value", "absolute_value"],
            cmap=default_cmap,
            show_colorbar=True,
            titles=["Original", f"{method_name} - Heat Map", f"{method_name} - Blended"],
            fig_size=(15, 5),
            use_pyplot=False
        )
        
        # 전체 제목 추가
        if title_prefix:
            fig.suptitle(title_prefix, fontsize=14, y=1.02)
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.close(fig)
        
        return fig
    
    def analyze_dataset(self, dataset_path, dataset_name, num_samples=20, 
                       methods=['integrated_gradients'], save_dir=None):
        """단일 데이터셋 분석 - 메모리 최적화 버전"""
        
        print(f"\n{'='*60}")
        print(f"Analyzing dataset: {dataset_name}")
        print(f"Path: {dataset_path}")
        print(f"{'='*60}\n")
        
        # 이미지 파일 리스트 가져오기
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(Path(dataset_path).glob(f'*{ext}'))
            image_files.extend(Path(dataset_path).glob(f'*{ext.upper()}'))
        
        if not image_files:
            print(f"No images found in {dataset_path}")
            return None
        
        print(f"Found {len(image_files)} images in dataset")
        
        # 샘플링
        if num_samples and num_samples < len(image_files):
            image_files = random.sample(image_files, num_samples)
        
        print(f"Analyzing {len(image_files)} sampled images")
        
        # 결과 저장
        results = {
            'dataset_name': dataset_name,
            'dataset_path': dataset_path,
            'num_samples': len(image_files),
            'predictions': [],
            'probabilities': [],
            'image_results': []
        }
        
        # 각 이미지 분석
        for idx, image_path in enumerate(tqdm(image_files, desc=f"Processing {dataset_name}")):
            
            try:
                # 이미지 로드 및 전처리
                original_img, transformed_img, input_tensor = self.load_and_preprocess_image(str(image_path))
                
                # 각 방법별로 attribution 계산
                image_result = {
                    'image_path': str(image_path),
                    'image_name': image_path.name,
                    'methods': {}
                }
                
                for method in methods:
                    try:
                        # Attribution 계산
                        attributions, prob, prediction = self.compute_attributions(
                            input_tensor, method=method
                        )
                        
                        # 결과 저장
                        results['predictions'].append(prediction)
                        results['probabilities'].append(prob)
                        
                        # 저장 경로 설정
                        save_path = None
                        if save_dir:
                            method_save_dir = os.path.join(save_dir, dataset_name, method)
                            os.makedirs(method_save_dir, exist_ok=True)
                            save_path = os.path.join(method_save_dir, f"{image_path.stem}_{method}.png")
                        
                        # 시각화
                        title_prefix = f"{dataset_name} - {'FAKE' if prediction == 1 else 'REAL'} (prob: {prob:.3f})"
                        fig = self.visualize_attributions(
                            attributions, transformed_img, original_img,
                            method, save_path, title_prefix
                        )
                        
                        image_result['methods'][method] = {
                            'probability': prob,
                            'prediction': prediction,
                            'save_path': save_path
                        }
                        
                        # 메모리 정리 - 매 메서드마다
                        del attributions
                        del fig
                        torch.cuda.empty_cache()
                        
                    except Exception as e:
                        print(f"Error with method {method} on image {image_path.name}: {e}")
                        continue
                
                results['image_results'].append(image_result)
                
                # 메모리 정리 - 매 이미지마다
                del original_img, transformed_img, input_tensor
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"Error processing image {image_path.name}: {e}")
                continue
        
        # 통계 계산
        if results['probabilities']:
            results['statistics'] = self._calculate_statistics(results)
        else:
            results['statistics'] = None
        
        return results
    
    def _calculate_statistics(self, results):
        """데이터셋 결과 통계 계산"""
        probs = np.array(results['probabilities'])
        preds = np.array(results['predictions'])
        
        stats = {
            'mean_probability': float(np.mean(probs)),
            'std_probability': float(np.std(probs)),
            'min_probability': float(np.min(probs)),
            'max_probability': float(np.max(probs)),
            'num_fake_predictions': int(np.sum(preds == 1)),
            'num_real_predictions': int(np.sum(preds == 0)),
            'fake_ratio': float(np.mean(preds))
        }
        
        return stats
    
    def create_summary_visualization(self, all_results, save_dir):
        """전체 결과 요약 시각화"""
        
        # 데이터셋별 통계 수집
        dataset_names = []
        mean_probs = []
        fake_ratios = []
        
        for result in all_results:
            if result is not None:
                dataset_names.append(result['dataset_name'])
                mean_probs.append(result['statistics']['mean_probability'])
                fake_ratios.append(result['statistics']['fake_ratio'])
        
        # 시각화
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # 1. Mean probability by dataset
        ax1 = axes[0]
        colors = ['red' if 'real' in name.lower() else 'blue' for name in dataset_names]
        bars1 = ax1.bar(range(len(dataset_names)), mean_probs, color=colors, alpha=0.7)
        ax1.set_xticks(range(len(dataset_names)))
        ax1.set_xticklabels(dataset_names, rotation=45, ha='right')
        ax1.set_ylabel('Mean Fake Probability')
        ax1.set_title('Average Fake Probability by Dataset')
        ax1.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Decision Threshold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 값 표시
        for bar, prob in zip(bars1, mean_probs):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{prob:.3f}', ha='center', va='bottom')
        
        # 2. Fake prediction ratio by dataset
        ax2 = axes[1]
        bars2 = ax2.bar(range(len(dataset_names)), fake_ratios, color=colors, alpha=0.7)
        ax2.set_xticks(range(len(dataset_names)))
        ax2.set_xticklabels(dataset_names, rotation=45, ha='right')
        ax2.set_ylabel('Fake Prediction Ratio')
        ax2.set_title('Proportion of Images Predicted as Fake')
        ax2.set_ylim([0, 1])
        ax2.axhline(y=0.5, color='black', linestyle='--', alpha=0.5)
        ax2.grid(True, alpha=0.3)
        
        # 값 표시
        for bar, ratio in zip(bars2, fake_ratios):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{ratio:.2%}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_dir:
            summary_path = os.path.join(save_dir, 'summary_statistics.png')
            fig.savefig(summary_path, dpi=150, bbox_inches='tight')
            print(f"Saved summary visualization to {summary_path}")
        
        plt.show()
        
        return fig
    
    def save_results_json(self, all_results, save_dir):
        """결과를 JSON 파일로 저장"""
        
        # JSON serializable 형태로 변환
        json_results = []
        for result in all_results:
            if result is not None:
                json_result = {
                    'dataset_name': result['dataset_name'],
                    'dataset_path': result['dataset_path'],
                    'num_samples': result['num_samples'],
                    'statistics': result['statistics'],
                    'image_results': []
                }
                
                # 이미지별 결과 간소화
                for img_result in result['image_results']:
                    json_img = {
                        'image_name': img_result['image_name'],
                        'methods': {}
                    }
                    for method, method_result in img_result['methods'].items():
                        json_img['methods'][method] = {
                            'probability': method_result['probability'],
                            'prediction': method_result['prediction']
                        }
                    json_result['image_results'].append(json_img)
                
                json_results.append(json_result)
        
        # JSON 파일 저장
        json_path = os.path.join(save_dir, 'analysis_results.json')
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"Saved analysis results to {json_path}")


def analyze_all_datasets(base_path, num_samples=20, methods=['integrated_gradients'], 
                        save_dir=None, include_postprocessing=False):
    """모든 데이터셋 분석"""
    
    # Analyzer 초기화
    analyzer = DatasetAttributionAnalyzer()
    
    # 데이터셋 경로 설정
    datasets = []
    
    # images 폴더의 데이터셋
    images_path = os.path.join(base_path, 'images')
    if os.path.exists(images_path):
        for subdir in os.listdir(images_path):
            subdir_path = os.path.join(images_path, subdir)
            if os.path.isdir(subdir_path):
                datasets.append((subdir_path, subdir))
    
    # with_postprocessing 폴더의 데이터셋 (옵션)
    if include_postprocessing:
        postproc_path = os.path.join(base_path, 'with_postprocessing')
        if os.path.exists(postproc_path):
            for subdir in os.listdir(postproc_path):
                subdir_path = os.path.join(postproc_path, subdir)
                if os.path.isdir(subdir_path):
                    datasets.append((subdir_path, f"{subdir}_postproc"))
    
    print(f"Found {len(datasets)} datasets to analyze")
    
    # 타임스탬프 추가
    if save_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(save_dir, f"attribution_analysis_{timestamp}")
        os.makedirs(save_dir, exist_ok=True)
    
    # 각 데이터셋 분석
    all_results = []
    
    for dataset_path, dataset_name in datasets:
        result = analyzer.analyze_dataset(
            dataset_path=dataset_path,
            dataset_name=dataset_name,
            num_samples=num_samples,
            methods=methods,
            save_dir=save_dir
        )
        all_results.append(result)
        
        # 중간 결과 출력
        if result:
            print(f"\n--- {dataset_name} Statistics ---")
            print(f"Mean fake probability: {result['statistics']['mean_probability']:.3f}")
            print(f"Fake prediction ratio: {result['statistics']['fake_ratio']:.1%}")
            print(f"Predictions - Fake: {result['statistics']['num_fake_predictions']}, "
                  f"Real: {result['statistics']['num_real_predictions']}")
    
    # 요약 시각화 생성
    if save_dir:
        analyzer.create_summary_visualization(all_results, save_dir)
        analyzer.save_results_json(all_results, save_dir)
    
    return all_results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Dataset-wise Attribution Analysis')
    parser.add_argument('--dataset_path', type=str, required=True, 
                       help='Base path to dataset folder')
    parser.add_argument('--num_samples', type=int, default=20,
                       help='Number of samples per dataset')
    parser.add_argument('--methods', nargs='+', 
                       default=['integrated_gradients', 'gradient_shap'],
                       choices=['integrated_gradients', 'integrated_gradients_noise', 
                               'gradient_shap', 'saliency', 'occlusion', 'deeplift', 'layer_grad_cam'],
                       help='Attribution methods to use')
    parser.add_argument('--save_dir', type=str, default='./attribution_results',
                       help='Directory to save results')
    parser.add_argument('--include_postprocessing', action='store_true',
                       help='Include postprocessed datasets in analysis')
    parser.add_argument('--model', type=str, default='ours-sync',
                       help='Model name to use')
    parser.add_argument('--weights_dir', type=str, default='./weights',
                       help='Weights directory')
    
    args = parser.parse_args()
    
    print(f"Starting dataset-wise attribution analysis...")
    print(f"Dataset path: {args.dataset_path}")
    print(f"Samples per dataset: {args.num_samples}")
    print(f"Methods: {args.methods}")
    print(f"Include postprocessing: {args.include_postprocessing}")
    
    # 분석 실행
    results = analyze_all_datasets(
        base_path=args.dataset_path,
        num_samples=args.num_samples,
        methods=args.methods,
        save_dir=args.save_dir,
        include_postprocessing=args.include_postprocessing
    )
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print(f"Results saved to: {args.save_dir}")
    print("="*60)


if __name__ == "__main__":
    main()