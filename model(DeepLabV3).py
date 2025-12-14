"""
model(DeepLabV3).py - DeepLabV3 模型定義
獨立模型定義，供 DeepLabV3.py 和其他腳本使用
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.segmentation as segmentation
from pathlib import Path
import numpy as np
from PIL import Image
import cv2


class DeepLabV3(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, backbone='resnet50', pretrained=True):
        super().__init__()
        # 載入預訓練的 DeepLabV3
        if backbone == 'resnet50':
            self.deeplab = segmentation.deeplabv3_resnet50(
                weights='DEFAULT' if pretrained else None,
                num_classes=21  # 預設是 21 classes (COCO)
            )
        elif backbone == 'resnet101':
            self.deeplab = segmentation.deeplabv3_resnet101(
                weights='DEFAULT' if pretrained else None,
                num_classes=21
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # 修改輸入層以接受 1 channel grayscale 輸入
        # 原始 ResNet 第一層是 Conv2d(3, 64, ...)，我們需要改為 Conv2d(1, 64, ...)
        original_conv = self.deeplab.backbone.conv1
        self.deeplab.backbone.conv1 = nn.Conv2d(
            in_ch,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None
        )

        # 初始化新的第一層權重（從原始權重平均或複製）
        with torch.no_grad():
            if in_ch == 1:
                # 如果是 1 channel，將 3 channel 的權重平均
                new_weight = original_conv.weight.mean(dim=1, keepdim=True)
                self.deeplab.backbone.conv1.weight.copy_(new_weight)
            else:
                # 如果是其他 channel 數，使用原始權重的一部分
                self.deeplab.backbone.conv1.weight.copy_(original_conv.weight[:, :in_ch, :, :])

        # 修改輸出層以輸出 1 channel (binary segmentation)
        self.deeplab.classifier[4] = nn.Conv2d(
            self.deeplab.classifier[4].in_channels,
            out_ch,
            kernel_size=1
        )

        # 移除 aux_classifier（如果有的話），因為我們只需要主要輸出
        if hasattr(self.deeplab, 'aux_classifier'):
            self.deeplab.aux_classifier = None

    def forward(self, x):
        # DeepLabV3 的 forward 返回 OrderedDict，我們需要提取 'out' key
        output = self.deeplab(x)
        if isinstance(output, dict):
            output = output['out']

        # 確保輸出尺寸與輸入一致（DeepLabV3 輸出可能比輸入小）
        if output.shape[2:] != x.shape[2:]:
            output = F.interpolate(
                output,
                size=x.shape[2:],
                mode='bilinear',
                align_corners=False
            )

        return output


class DeepLabV3WithPreprocessor(nn.Module):
    """
    包裝 DeepLabV3 模型，包含 preprocessor 和 postprocessor
    與 train2.py 中的 FoamSemDataset 使用相同的前處理邏輯
    """
    def __init__(self, base_model: DeepLabV3, 
                 resize_size: tuple = None,
                 keep_aspect_ratio: bool = True,
                 apply_normalization: bool = True,
                 save_prediction_mask: bool = False,
                 save_prediction_image: bool = False,
                 prediction_save_dir: str = None,
                 prediction_filename_prefix: str = None):
        super().__init__()
        self.base_model = base_model
        self.image_counter = 0
        self.resize_size = resize_size  # (H, W) 或 None
        self.keep_aspect_ratio = keep_aspect_ratio
        self.apply_normalization = apply_normalization
        self.save_prediction_mask = save_prediction_mask
        self.save_prediction_image = save_prediction_image
        self.prediction_filename_prefix = prediction_filename_prefix if prediction_filename_prefix else "pred_"
        
        # ImageNet 標準化參數（與 train2.py 一致）
        self.mean = 0.485  # ImageNet mean（單通道使用平均值）
        self.std = 0.229   # ImageNet std（單通道使用平均值）
        
        # 保存每張圖片的原始尺寸和padding信息（用於postprocessor）
        self.image_metadata = {}
        self.image_names = {}  # 保存圖片名稱（用於保存預測結果）
        
        # 設置預測結果保存目錄
        if save_prediction_mask or save_prediction_image:
            if prediction_save_dir is None:
                prediction_save_dir = Path.cwd() / "predictions"
            else:
                prediction_save_dir = Path(prediction_save_dir)
                # 如果不是絕對路徑，轉換為絕對路徑
                if not prediction_save_dir.is_absolute():
                    # 嘗試相對於當前工作目錄
                    prediction_save_dir = Path.cwd() / prediction_save_dir
            
            self.prediction_save_dir = Path(prediction_save_dir).resolve()  # 使用 resolve() 獲取絕對路徑
            self.prediction_save_dir.mkdir(parents=True, exist_ok=True)
            if save_prediction_mask:
                (self.prediction_save_dir / "masks").mkdir(parents=True, exist_ok=True)
                print(f"[Preprocessor] Mask 保存目錄: {self.prediction_save_dir / 'masks'}")
            if save_prediction_image:
                (self.prediction_save_dir / "images").mkdir(parents=True, exist_ok=True)
                print(f"[Preprocessor] Image 保存目錄: {self.prediction_save_dir / 'images'}")
            print(f"[Preprocessor] 預測結果保存目錄（絕對路徑）: {self.prediction_save_dir}")
        else:
            self.prediction_save_dir = None
        
        # 打印配置
        print(f"[Preprocessor] 配置:")
        print(f"  - Resize size: {self.resize_size if self.resize_size else 'None (不resize)'}")
        print(f"  - Keep aspect ratio: {self.keep_aspect_ratio}")
        print(f"  - Apply normalization: {self.apply_normalization} (mean={self.mean}, std={self.std})")
        print(f"  - Save prediction mask: {self.save_prediction_mask}")
        print(f"  - Save prediction image: {self.save_prediction_image}")
    
    def forward(self, x, image_names: list = None):
        """
        Forward pass with preprocessor and postprocessor
        
        Args:
            x: 輸入 tensor 或 numpy array 或 PIL Image
            image_names: 可選的圖片名稱列表（用於保存預測結果）
        """
        # 獲取模型設備
        device = next(self.base_model.parameters()).device
        
        # 處理非 tensor 輸入（從 evaluator 來的可能是 numpy array）
        if not isinstance(x, torch.Tensor):
            x = self._convert_to_tensor(x, device=device)
        else:
            # 確保輸入 tensor 在正確的設備上
            if x.device != device:
                x = x.to(device)
        
        # 記錄原始尺寸
        original_shape = x.shape  # (B, C, H, W)
        batch_size = original_shape[0]
        original_h, original_w = original_shape[2], original_shape[3]
        
        print(f"[Preprocessor] 原始影像 size: {original_shape}")
        
        # 保存圖片名稱（如果提供）
        if image_names is not None:
            for i in range(batch_size):
                if i < len(image_names):
                    self.image_names[self.image_counter + i] = image_names[i]
        
        # 在 preprocessor 之前保存原始圖片（如果需要）
        if self.save_prediction_image:
            if self.prediction_save_dir is None:
                print(f"[Preprocessor] ⚠️  警告：save_prediction_image=True 但 prediction_save_dir=None，跳過保存")
            else:
                self._save_original_images(x, batch_size)
        
        # Preprocessor: resize 和 padding（與 train2.py 一致）
        processed_x, metadata_list = self._preprocess(x, device=device)
        
        # 保存每張圖片的metadata（用於postprocessor）
        for i in range(batch_size):
            self.image_metadata[self.image_counter + i] = metadata_list[i]
        
        # 顯示處理後的影像 size（總是顯示）
        print(f"[Preprocessor] 處理後影像 size: {processed_x.shape}")
        
        # 通過 base model
        output = self.base_model(processed_x)
        
        # Postprocessor: 去除padding 和 inverse resize，並保存 mask（如果需要）
        output = self._postprocess(output, batch_size)
        
        return output
    
    def _convert_to_tensor(self, x, device=None):
        """將 numpy array 或 PIL Image 轉換為 tensor"""
        if isinstance(x, np.ndarray):
            # numpy array -> tensor
            if x.dtype != np.float32:
                x = x.astype(np.float32)
            if x.max() > 1.0:
                x = x / 255.0  # 歸一化到 [0, 1]
            if len(x.shape) == 2:
                x = x[np.newaxis, :, :]  # (H, W) -> (1, H, W)
            elif len(x.shape) == 3:
                if x.shape[0] == 1 or x.shape[0] == 3:
                    pass  # (C, H, W)
                else:
                    x = x.transpose(2, 0, 1)  # (H, W, C) -> (C, H, W)
            x = torch.from_numpy(x)
            if len(x.shape) == 3:
                x = x.unsqueeze(0)  # (C, H, W) -> (1, C, H, W)
        elif isinstance(x, Image.Image):
            # PIL Image -> numpy -> tensor
            x = np.array(x.convert("L"), dtype=np.float32) / 255.0
            x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        else:
            raise TypeError(f"不支持的輸入類型: {type(x)}")
        
        # 移動到指定設備
        if device is not None:
            x = x.to(device)
        return x
    
    def _preprocess(self, x: torch.Tensor, device=None):
        """
        Preprocessor: 與 train2.py 的 FoamSemDataset._letterbox_padding 一致
        1. 保持長寬比 resize
        2. 中心放置，zero padding
        3. ImageNet 標準化
        
        返回處理後的tensor和metadata列表
        """
        batch_size = x.shape[0]
        metadata_list = []
        
        if self.resize_size is None:
            # 不需要resize
            print(f"[Preprocessor] 跳過resize（resize_size=None）")
            # 確保輸入在 [0, 1] 範圍內
            if x.max() > 1.0:
                x = x / 255.0
            
            # ImageNet 標準化（如果啟用）
            if self.apply_normalization:
                x = (x - self.mean) / self.std
                print(f"[Preprocessor] 應用標準化: mean={self.mean}, std={self.std}")
            else:
                print(f"[Preprocessor] 跳過標準化")
            
            for i in range(batch_size):
                metadata_list.append({
                    'original_size': (x.shape[2], x.shape[3]),
                    'processed_size': (x.shape[2], x.shape[3]),
                    'padding': None,
                    'resize_applied': False
                })
            return x, metadata_list
        
        target_h, target_w = self.resize_size
        processed_batch = []
        
        for i in range(batch_size):
            img = x[i]  # (C, H, W)
            original_h, original_w = img.shape[1], img.shape[2]
            
            metadata = {
                'original_size': (original_h, original_w),
                'resize_applied': True
            }
            
            # 確保輸入在 [0, 1] 範圍內（如果是 [0, 255]）
            if img.max() > 1.0:
                img = img / 255.0
            
            # 轉換為 numpy 進行處理
            img_np = img[0].cpu().numpy()  # (H, W)
            img_np = (img_np * 255).astype(np.uint8)  # 轉回 uint8 用於 cv2
            
            if self.keep_aspect_ratio:
                # 保持長寬比，使用 letterbox padding
                padded_img, pad_metadata = self._letterbox_padding(
                    img_np, target_h, target_w, is_mask=False
                )
                
                # 轉回 tensor 並移動到正確的設備
                img_padded = torch.from_numpy(padded_img).float().div_(255.0).unsqueeze(0)  # (1, H, W)
                if device is not None:
                    img_padded = img_padded.to(device)
                
                # ImageNet 標準化（如果啟用）
                if self.apply_normalization:
                    img_padded = (img_padded - self.mean) / self.std
                    norm_info = f"標準化: mean={self.mean}, std={self.std}"
                else:
                    norm_info = "跳過標準化"
                
                # 保存 metadata
                metadata['padding'] = pad_metadata['padding']
                metadata['resized_size'] = pad_metadata['resized_size']
                metadata['processed_size'] = (target_h, target_w)
                
                print(f"[Preprocessor] 圖片 {i+1}: {original_h}×{original_w} -> resize {pad_metadata['resized_size']} -> padding -> {target_h}×{target_w} ({norm_info})")
            else:
                # 不保持長寬比，直接 resize 到目標尺寸
                import cv2
                img_resized = cv2.resize(img_np, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                
                # 轉回 tensor 並移動到正確的設備
                img_padded = torch.from_numpy(img_resized).float().div_(255.0).unsqueeze(0)  # (1, H, W)
                if device is not None:
                    img_padded = img_padded.to(device)
                
                # ImageNet 標準化（如果啟用）
                if self.apply_normalization:
                    img_padded = (img_padded - self.mean) / self.std
                    norm_info = f"標準化: mean={self.mean}, std={self.std}"
                else:
                    norm_info = "跳過標準化"
                
                # 保存 metadata（無 padding）
                metadata['padding'] = None
                metadata['resized_size'] = (target_h, target_w)
                metadata['processed_size'] = (target_h, target_w)
                
                print(f"[Preprocessor] 圖片 {i+1}: {original_h}×{original_w} -> resize ({target_h}, {target_w}) -> w/o padding -> {target_h}×{target_w} ({norm_info})")
            
            processed_batch.append(img_padded)
            metadata_list.append(metadata)
        
        # 堆疊成batch
        processed_x = torch.stack(processed_batch, dim=0)
        return processed_x, metadata_list
    
    def _letterbox_padding(self, img: np.ndarray, target_h: int, target_w: int, is_mask: bool = False):
        """
        保持長寬比，將圖片resize後放在中心，其餘zero padding
        與 train2.py 的 FoamSemDataset._letterbox_padding 完全一致
        
        Args:
            img: (H, W) numpy array (uint8)
            target_h: 目標高度
            target_w: 目標寬度
            is_mask: 是否為mask（使用nearest interpolation）
        
        Returns:
            padded_img: (target_h, target_w) numpy array (uint8)
            metadata: dict with padding info
        """
        h, w = img.shape[:2]
        
        # 計算縮放比例（保持長寬比）
        scale = min(target_h / h, target_w / w)
        new_h = int(h * scale)
        new_w = int(w * scale)
        
        # Resize
        if is_mask:
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        else:
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # 計算padding（中心放置）
        pad_h = target_h - new_h
        pad_w = target_w - new_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        # Zero padding
        if len(img_resized.shape) == 2:
            # 單通道
            padded = np.pad(img_resized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
        else:
            # 多通道
            padded = np.pad(img_resized, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode='constant', constant_values=0)
        
        metadata = {
            'original_size': (h, w),
            'resized_size': (new_h, new_w),
            'padding': (pad_top, pad_bottom, pad_left, pad_right) if (pad_h > 0 or pad_w > 0) else None
        }
        
        return padded, metadata
    
    def _postprocess(self, output: torch.Tensor, batch_size: int):
        """
        Postprocessor: 去除padding 和 inverse resize
        與 train2.py 的邏輯一致，使用 nearest interpolation 保持 binary 特性
        """
        processed_batch = []
        
        for i in range(batch_size):
            mask = output[i]  # (C, H, W)
            idx = self.image_counter + i
            
            if idx not in self.image_metadata:
                print(f"[Postprocessor] 警告：找不到圖片 {idx} 的metadata，跳過postprocess")
                processed_batch.append(mask)
                continue
            
            metadata = self.image_metadata[idx]
            original_h, original_w = metadata['original_size']
            
            # 步驟1: 去除padding（如果有）
            if metadata['padding'] is not None:
                pad = metadata['padding']  # (pad_top, pad_bottom, pad_left, pad_right)
                h, w = mask.shape[1], mask.shape[2]
                
                # 計算裁剪區域
                pad_top, pad_bottom, pad_left, pad_right = pad
                top = pad_top
                bottom = h - pad_bottom
                left = pad_left
                right = w - pad_right
                
                mask = mask[:, top:bottom, left:right]
                resized_h, resized_w = metadata['resized_size']
                
                print(f"[Postprocessor] 圖片 {i+1}: 去除padding {h}×{w} -> {resized_h}×{resized_w}")
            else:
                # 沒有padding，直接使用當前尺寸
                resized_h, resized_w = mask.shape[1], mask.shape[2]
                if 'resized_size' in metadata:
                    resized_h, resized_w = metadata['resized_size']
            
            # 步驟2: Inverse resize（恢復到原始尺寸）
            # 注意：mask是binary data，使用nearest interpolation保持二值化
            if metadata['resize_applied']:
                mask = F.interpolate(
                    mask.unsqueeze(0),
                    size=(original_h, original_w),
                    mode='nearest',  # 使用nearest保持binary特性
                    align_corners=None  # nearest模式不支持align_corners
                ).squeeze(0)
                
                print(f"[Postprocessor] 圖片 {i+1}: inverse resize {resized_h}×{resized_w} -> {original_h}×{original_w} (nearest interpolation)")
            else:
                print(f"[Postprocessor] 圖片 {i+1}: 跳過inverse resize（未應用resize）")
            
            # 保存處理後的 mask（如果需要）
            if self.save_prediction_mask:
                if self.prediction_save_dir is None:
                    print(f"[Postprocessor] ⚠️  警告：save_prediction_mask=True 但 prediction_save_dir=None，跳過保存")
                else:
                    self._save_mask(mask, idx, i)
            
            processed_batch.append(mask)
        
        # 堆疊成batch
        processed_output = torch.stack(processed_batch, dim=0)
        
        # 清理metadata和圖片名稱（避免記憶體累積）
        for i in range(batch_size):
            idx = self.image_counter + i
            if idx in self.image_metadata:
                del self.image_metadata[idx]
            if idx in self.image_names:
                del self.image_names[idx]
        
        self.image_counter += batch_size
        
        return processed_output
    
    def _save_original_images(self, x: torch.Tensor, batch_size: int):
        """在 preprocessor 之前保存原始圖片到 /images 目錄"""
        if not self.save_prediction_image:
            return
        
        try:
            # 確保 tensor 在 CPU 上
            if x.is_cuda:
                x_cpu = x.cpu()
            else:
                x_cpu = x
            
            for i in range(batch_size):
                idx = self.image_counter + i
                img_tensor = x_cpu[i]  # (C, H, W)
                
                # 獲取圖片名稱（如果有的話）
                if idx in self.image_names:
                    img_name = Path(self.image_names[idx]).stem
                else:
                    # 使用自定義前綴，格式：prefix + 4位數字（從0001開始）
                    img_name = f"{self.prediction_filename_prefix}{idx+1:04d}"
                
                # 轉換為 numpy array
                if img_tensor.dim() == 3:
                    if img_tensor.shape[0] == 1:
                        img_array = img_tensor[0].numpy()  # (H, W)
                    else:
                        img_array = img_tensor.permute(1, 2, 0).numpy()  # (H, W, C)
                else:
                    img_array = img_tensor.numpy()
                
                # 正規化到 0-255 範圍（原始輸入應該在 [0, 1]）
                if img_array.max() <= 1.0:
                    img_array = (img_array * 255).astype(np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)
                
                # 保存為 PNG（使用與 mask 相同的文件名格式，不含 _image 後綴）
                img_pil = Image.fromarray(img_array, mode='L')
                img_path = self.prediction_save_dir / "images" / f"{img_name}.png"
                img_pil.save(img_path)
                print(f"[Preprocessor] 已保存原始影像: {img_path.name} (size: {img_array.shape})")
            
        except Exception as e:
            print(f"[Preprocessor] 保存原始影像失敗: {e}")
            import traceback
            traceback.print_exc()
    
    def _save_mask(self, mask: torch.Tensor, idx: int, batch_idx: int):
        """保存處理後的 mask 到 /masks 目錄"""
        if not self.save_prediction_mask:
            return
        
        try:
            # 確保 tensor 在 CPU 上
            if mask.is_cuda:
                mask = mask.cpu()
            
            # 獲取圖片名稱（如果有的話）
            if idx in self.image_names:
                img_name = Path(self.image_names[idx]).stem
            else:
                # 使用自定義前綴，格式：prefix + 4位數字（從0001開始）
                img_name = f"{self.prediction_filename_prefix}{idx+1:04d}"
            
            # 轉換為 binary mask
            if mask.dim() == 3:
                mask_array = mask[0].numpy()  # (H, W)
            else:
                mask_array = mask.numpy()
            
            # 應用 sigmoid 並二值化
            mask_probs = torch.sigmoid(torch.from_numpy(mask_array))
            mask_binary = (mask_probs > 0.5).numpy().astype(np.uint8) * 255
            
            # 保存為 PNG（使用與 image 相同的文件名格式，不含 _mask 後綴）
            mask_img = Image.fromarray(mask_binary, mode='L')
            mask_path = self.prediction_save_dir / "masks" / f"{img_name}.png"
            mask_img.save(mask_path)
            print(f"[Postprocessor] 已保存預測 mask: {mask_path.name} (size: {mask_array.shape})")
            
        except Exception as e:
            print(f"[Postprocessor] 保存 mask 失敗: {e}")
            import traceback
            traceback.print_exc()

