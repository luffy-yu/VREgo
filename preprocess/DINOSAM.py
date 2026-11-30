# -*- coding: utf-8 -*-
# @FileName: DINOSAM.py

"""
====================================================================================================
Grounding DINO + SAM 2 on one frame (DINOSAM.py)
====================================================================================================

Description:
    The detector-and-segmenter that preprocess/Sam2VideoBackend.py runs on its keyframes:
    Grounding DINO turns a text prompt into boxes, SAM 2's image predictor turns the boxes into
    one mask. Between keyframes, SAM 2's video predictor carries the masks.

Technical Specifics:
    - Grounding DINO: Text-to-Box detection.
    - SAM2: Box-to-Mask segmentation.
====================================================================================================
"""

import gc

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


class DINOSAMEngine:
    """Model Engine for DINO and SAM2."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"║ [System] Initializing Models on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(self.cfg.dino_model_id)
        self.dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(self.cfg.dino_model_id).to(self.device)

        ckpt_path = hf_hub_download(repo_id=self.cfg.sam2_repo_id, filename=self.cfg.sam2_checkpoint_name)
        self.predictor = SAM2ImagePredictor(build_sam2(self.cfg.sam2_config, ckpt_path, device=self.device))

    def predict_frame_internal(self, image_np, text_prompt, best_only=False):
        """Internal prediction function using pre-set image in predictor.

        [VREgo] `best_only`: keep the highest-scoring box instead of merging every box
        above the threshold into one mask. For a prompt that names ONE object. Two objects
        standing next to each other each draw a weak second box from the other's prompt
        (0.31-0.36 against 0.72-0.87 for the right one, on the pilot takes), and a merged mask
        then covers both.
        """
        image_pil = Image.fromarray(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))
        W, H = image_pil.size

        inputs = self.processor(images=image_pil, text=text_prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.dino_model(**inputs)

        logits = outputs.logits.sigmoid()[0]
        boxes = outputs.pred_boxes[0]

        mask_filter = logits.max(-1)[0] > self.cfg.box_threshold
        filtered_logits = logits[mask_filter]
        filtered_boxes = boxes[mask_filter]

        if len(filtered_boxes) == 0:
            return None, 0.0, None, None

        if best_only and len(filtered_boxes) > 1:
            best = int(filtered_logits.max(-1)[0].argmax())
            filtered_logits, filtered_boxes = filtered_logits[best:best + 1], filtered_boxes[best:best + 1]

        confidences = filtered_logits.max(-1)[0].cpu().numpy()
        avg_conf = np.mean(confidences)

        pixel_boxes = filtered_boxes * torch.Tensor([W, H, W, H]).to(self.device)
        cx, cy, w, h = pixel_boxes.unbind(-1)
        x1, y1 = cx - 0.5 * w, cy - 0.5 * h
        x2, y2 = cx + 0.5 * w, cy + 0.5 * h
        input_boxes = torch.stack([x1, y1, x2, y2], dim=-1).cpu().numpy()

        masks, _, _ = self.predictor.predict(box=input_boxes, multimask_output=False)

        combined_mask = np.any(masks.squeeze(), axis=0) if masks.ndim > 3 else masks.squeeze()
        if combined_mask.ndim > 2:
            combined_mask = np.any(combined_mask, axis=0)

        return (combined_mask.astype(np.uint8) * 255), avg_conf, input_boxes, confidences

    def cleanup(self):
        """Release resources."""
        print("║ [Cleanup] Releasing Engine Resources...")
        if hasattr(self, 'dino_model'): self.dino_model.to("cpu"); del self.dino_model
        if hasattr(self, 'predictor'): self.predictor.model.to("cpu"); del self.predictor
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
