#!/usr/bin/env python
# coding: utf-8

"""
Attribution Analysis for AlignedForensics Detector Model
Based on Captum library for interpretability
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


def load_detector_model(model_name='ours-sync', weights_dir='./weights'):
    """AlignedForensics detector 모델 로드"""
    # Config 파일 읽기
    with open(os.path.join(weights_dir, model_name, 'config.yaml')) as fid:
        data = yaml.load(fid, Loader=yaml.FullLoader)
    
    model_path = os.path.join(weights_dir, model_name, data['weights_file'])
    arch = data['arch']
    norm_type = data['norm_type']
    patch_size = data['patch_size']
    
    # 모델 생성 및 weights 로드
    model = create_architecture(arch)
    model = load_weights(model, model_path)
    model = model.to(device).eval()
    
    print(f"Loaded model: {model_name}")
    print(f"Architecture: {arch}")
    print(f"Normalization: {norm_type}")
    
    return model, norm_type, patch_size


def prepare_image_transform(norm_type='resnet', patch_size=None):
    """이미지 전처리 파이프라인 생성"""
    transform_list = []
    
    # Resize/Crop if needed
    if patch_size is not None:
        if patch_size == 'Clip224':
            transform_list.append(Resize(224, interpolation=InterpolationMode.BICUBIC))
            transform_list.append(CenterCrop((224, 224)))
        elif isinstance(patch_size, (tuple, list)):
            transform_list.append(Resize(*patch_size))
    
    # ToTensor 변환
    transform_list.append(ToTensor())
    
    # Normalization
    if norm_type.upper() == 'IMAGENET':
        normalize = make_normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    elif norm_type.upper() == 'RESNET':
        # ResNet의 기본 normalization
        normalize = make_normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    elif norm_type.upper() == 'CLIP':
        normalize = make_normalize([0.48145466, 0.4578275, 0.40821073], 
                                  [0.26862954, 0.26130258, 0.27577711])
    else:
        normalize = make_normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    
    return Compose(transform_list), normalize


def load_and_preprocess_image(image_path, transform, normalize):
    """이미지 로드 및 전처리"""
    img = Image.open(image_path).convert('RGB')
    
    # Transform 적용
    transformed_img = transform(img)
    
    # Normalize 적용
    normalized_img = normalize(transformed_img)
    
    # Batch dimension 추가
    input_tensor = normalized_img.unsqueeze(0).to(device)
    
    return img, transformed_img, input_tensor


def compute_attributions(model, input_tensor, method='integrated_gradients', **kwargs):
    """Attribution 계산"""
    
    # Forward pass로 예측값 확인
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()
        prediction = 1 if prob > 0.5 else 0  # 1: fake, 0: real
    
    print(f"Prediction: {'FAKE' if prediction == 1 else 'REAL'} (prob: {prob:.4f})")
    
    # Target은 모델의 출력 (binary classification이므로 target=0)
    target = 0
    
    attributions = None
    
    if method == 'integrated_gradients':
        ig = IntegratedGradients(model)
        attributions = ig.attribute(input_tensor, target=target, n_steps=kwargs.get('n_steps', 200))
        
    elif method == 'integrated_gradients_noise':
        ig = IntegratedGradients(model)
        noise_tunnel = NoiseTunnel(ig)
        attributions = noise_tunnel.attribute(
            input_tensor, 
            nt_samples=kwargs.get('nt_samples', 10),
            nt_type='smoothgrad_sq',
            target=target
        )

    elif method == 'layer_grad_cam':
        layer_grad_cam = LayerGradCam(model, model.layer4[1])
        attributions = layer_grad_cam.attribute(input_tensor, target=target)
        # LayerAttribution.interpolate(attributions)
            
    elif method == 'gradient_shap':
        gradient_shap = GradientShap(model)
        # Baseline 생성
        baseline = input_tensor * 0  # Zero baseline
        attributions = gradient_shap.attribute(
            input_tensor,
            n_samples=kwargs.get('n_samples', 50),
            stdevs=0.0001,
            baselines=baseline,
            target=target
        )
        
    elif method == 'saliency':
        saliency = Saliency(model)
        attributions = saliency.attribute(input_tensor, target=target)
        
    elif method == 'occlusion':
        occlusion = Occlusion(model)
        attributions = occlusion.attribute(
            input_tensor,
            strides=kwargs.get('strides', (3, 8, 8)),
            target=target,
            sliding_window_shapes=kwargs.get('window_shapes', (3, 15, 15)),
            baselines=0
        )
        
    elif method == 'deeplift':
        dl = DeepLift(model)
        baseline = input_tensor * 0
        attributions = dl.attribute(input_tensor, baseline, target=target)
    
    return attributions, prob, prediction


def visualize_attributions(attributions, transformed_img, original_img, 
                          method_name, save_path=None):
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
        ["all", "absolute_value", "absolute_value"],
        cmap=default_cmap,
        show_colorbar=True,
        titles=["Original", f"{method_name} - Heat Map", f"{method_name} - Blended"],
        fig_size=(15, 5),
        use_pyplot=False
    )
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()
    
    return fig


def analyze_image(image_path, model_name='ours-sync', weights_dir='./weights', 
                 methods=['integrated_gradients', 'gradient_shap', 'saliency'],
                 save_dir=None):
    """단일 이미지에 대한 전체 attribution 분석"""
    
    print(f"\n{'='*60}")
    print(f"Analyzing image: {image_path}")
    print(f"{'='*60}\n")
    
    # 모델 로드
    model, norm_type, patch_size = load_detector_model(model_name, weights_dir)
    
    # Transform 준비
    transform, normalize = prepare_image_transform(norm_type, patch_size)
    
    # 이미지 로드 및 전처리
    original_img, transformed_img, input_tensor = load_and_preprocess_image(
        image_path, transform, normalize
    )
    
    # 각 방법별로 attribution 계산 및 시각화
    results = {}
    
    for method in methods:
        print(f"\n--- {method.upper()} ---")
        
        # Attribution 계산
        attributions, prob, prediction = compute_attributions(
            model, input_tensor, method=method
        )
        
        # 저장 경로 설정
        save_path = None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            img_name = Path(image_path).stem
            save_path = os.path.join(save_dir, f"{img_name}_{method}.png")
        
        # 시각화
        fig = visualize_attributions(
            attributions, transformed_img, original_img,
            method, save_path
        )
        
        results[method] = {
            'attributions': attributions,
            'probability': prob,
            'prediction': prediction,
            'figure': fig
        }
        
        # 메모리 정리
        del attributions
        torch.cuda.empty_cache()
    
    return results


def batch_analysis(csv_path, model_name='ours-sync', weights_dir='./weights',
                  methods=['integrated_gradients'], num_samples=5, save_dir=None):
    """여러 이미지에 대한 배치 분석"""
    
    # CSV 읽기
    df = pd.read_csv(csv_path)
    
    # 샘플 선택
    if num_samples and num_samples < len(df):
        # Real과 Fake 균형있게 선택
        real_samples = df[df['typ'] == 'real'].sample(n=min(num_samples//2, len(df[df['typ'] == 'real'])))
        fake_samples = df[df['typ'] == 'fake'].sample(n=min(num_samples//2, len(df[df['typ'] == 'fake'])))
        df_samples = pd.concat([real_samples, fake_samples])
    else:
        df_samples = df
    
    print(f"Analyzing {len(df_samples)} images...")
    
    # 각 이미지 분석
    all_results = []
    
    for idx, row in df_samples.iterrows():
        image_path = row['filename']
        image_type = row['typ']
        
        print(f"\n[{idx+1}/{len(df_samples)}] Type: {image_type}")
        
        # 분석 실행
        results = analyze_image(
            image_path, 
            model_name=model_name,
            weights_dir=weights_dir,
            methods=methods,
            save_dir=save_dir
        )
        
        all_results.append({
            'image_path': image_path,
            'type': image_type,
            'results': results
        })
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Attribution Analysis for AlignedForensics')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--csv', type=str, help='Path to CSV file for batch processing')
    parser.add_argument('--model', type=str, default='ours-sync', help='Model name')
    parser.add_argument('--weights_dir', type=str, default='./weights', help='Weights directory')
    parser.add_argument('--methods', nargs='+', 
                       default=['integrated_gradients', 'gradient_shap', 'saliency', 'layer_grad_cam'],
                       help='Attribution methods to use')
    parser.add_argument('--num_samples', type=int, default=5, 
                       help='Number of samples for batch processing')
    parser.add_argument('--save_dir', type=str, default='./attribution_results',
                       help='Directory to save results')
    
    args = parser.parse_args()
    
    if args.image:
        # 단일 이미지 분석
        results = analyze_image(
            args.image,
            model_name=args.model,
            weights_dir=args.weights_dir,
            methods=args.methods,
            save_dir=args.save_dir
        )
        
    elif args.csv:
        # 배치 분석
        results = batch_analysis(
            args.csv,
            model_name=args.model,
            weights_dir=args.weights_dir,
            methods=args.methods,
            num_samples=args.num_samples,
            save_dir=args.save_dir
        )
        
    else:
        print("Please provide either --image or --csv argument")
        
    print("\nAnalysis complete!")







