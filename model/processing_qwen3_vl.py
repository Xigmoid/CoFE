
import numpy as np

from ...processing_utils import MultiModalData, ProcessingKwargs, ProcessorMixin
from ...utils import auto_docstring, logging

logger = logging.get_logger(__name__)

class Qwen3VLProcessorKwargs(ProcessingKwargs, total=False):
    _defaults = {
        "text_kwargs": {
            "padding": False,
            "return_token_type_ids": False,
            "return_mm_token_type_ids": True,
        },
        "videos_kwargs": {"return_metadata": True},
    }

@auto_docstring
class Qwen3VLProcessor(ProcessorMixin):
    valid_processor_kwargs = Qwen3VLProcessorKwargs

    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None, **kwargs):
        self.image_token = "<|image_pad|>" if not hasattr(tokenizer, "image_token") else tokenizer.image_token
        self.video_token = "<|video_pad|>" if not hasattr(tokenizer, "video_token") else tokenizer.video_token
        self.image_token_id = (
            tokenizer.image_token_id
            if getattr(tokenizer, "image_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.image_token)
        )
        self.video_token_id = (
            tokenizer.video_token_id
            if getattr(tokenizer, "video_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.video_token)
        )
        super().__init__(image_processor, tokenizer, video_processor, chat_template=chat_template)
        self.vision_start_token = (
            "<|vision_start|>" if not hasattr(tokenizer, "vision_start_token") else tokenizer.vision_start_token
        )
        self.vision_end_token = (
            "<|vision_end|>" if not hasattr(tokenizer, "vision_end_token") else tokenizer.vision_end_token
        )
        self.vision_start_token_id = (
            tokenizer.vision_start_token_id
            if getattr(tokenizer, "vision_start_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.vision_start_token)
        )
        self.vision_end_token_id = (
            tokenizer.vision_end_token_id
            if getattr(tokenizer, "vision_end_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.vision_end_token)
        )

        self.use_dual_branch = bool(getattr(image_processor, "use_dual_branch", False))
        self.num_query_tokens = int(getattr(image_processor, "num_query_tokens", 128))
        self.low_res_spatial_merge_size = int(getattr(image_processor, "low_res_spatial_merge_size", 2))
        self.low_res_downsample_ratio = float(getattr(image_processor, "low_res_downsample_ratio", 0.5))
        self.token_budget = int(getattr(image_processor, "token_budget", 224))

    def update_from_vision_config(self, vision_config) -> "Qwen3VLProcessor":
        if vision_config is None:
            return self
        mapping = {
            "use_dual_branch": "use_dual_branch",
            "num_query_tokens": "num_query_tokens",
            "low_res_spatial_merge_size": "low_res_spatial_merge_size",
        }
        for proc_attr, cfg_attr in mapping.items():
            if hasattr(vision_config, cfg_attr):
                value = getattr(vision_config, cfg_attr)
                setattr(self, proc_attr, value)
                if self.image_processor is not None and not hasattr(self.image_processor, cfg_attr):
                    setattr(self.image_processor, cfg_attr, value)
        return self

    def _build_low_res_pil(self, pil_image, ratio: float):
        try:
            from PIL import Image
        except ImportError as e:
            raise ImportError(
                "Pillow is required for auto low-res generation. Either install Pillow "
                "or pre-compute the low-res images and pass them via `images_low`."
            ) from e
        w, h = pil_image.size
        new_w = max(1, int(round(w * ratio)))
        new_h = max(1, int(round(h * ratio)))
        return pil_image.resize((new_w, new_h), resample=Image.BILINEAR)

    @staticmethod
    def _round_to_multiple(x: int, m: int) -> int:
        rounded = max(m, int(round(x / m)) * m)
        return rounded

    def _align_pil_to_divisor(self, pil_image, divisor: int | None = None):
        from PIL import Image
        if divisor is None:
            patch_size = getattr(self.image_processor, "patch_size", 16) or 16
            divisor = 4 * patch_size
        w, h = pil_image.size
        new_w = self._round_to_multiple(w, divisor)
        new_h = self._round_to_multiple(h, divisor)
        if (new_w, new_h) == (w, h):
            return pil_image
        return pil_image.resize((new_w, new_h), resample=Image.BILINEAR)

    def _compute_low_res_scales(self, image_grid_thw) -> list[float]:
        merge_size = self.image_processor.merge_size
        scales: list[float] = []
        for row in image_grid_thw:
            row_list = row.tolist() if hasattr(row, "tolist") else list(row)
            t, h, w = int(row_list[0]), int(row_list[1]), int(row_list[2])
            native_tokens = (t * h * w) // (merge_size ** 2)
            if native_tokens <= self.token_budget:
                scales.append(1.0)
            else:
                scale = (self.token_budget / max(native_tokens, 1)) ** 0.5
                scales.append(min(scale, 1.0))
        return scales

    def build_low_res_images(self, images, image_grid_thw=None):
        if not self.use_dual_branch:
            return None
        if image_grid_thw is None:
            return [self._build_low_res_pil(img, self.low_res_downsample_ratio) for img in images]
        scales = self._compute_low_res_scales(image_grid_thw)
        return [self._build_low_res_pil(img, s) for img, s in zip(images, scales)]

    def _num_image_tokens_for(self, image_grid_thw_row, low_res: bool = False) -> int:
        if not self.use_dual_branch:
            merge_size = self.image_processor.merge_size
            return int(image_grid_thw_row.prod().item()) // (merge_size ** 2)
        n_query = self.num_query_tokens
        merge = self.low_res_spatial_merge_size if low_res else self.image_processor.merge_size
        n = int(image_grid_thw_row.prod().item()) // (merge ** 2)
        return n_query + n

    def replace_image_token(self, image_inputs: dict, image_idx: int) -> str:
        if self.use_dual_branch:
            low_res_thw = image_inputs.get("image_grid_thw_low")
            if low_res_thw is None:
                raise ValueError(
                    "Dual branch is enabled but `image_grid_thw_low` is missing from image_inputs. "
                    "Make sure the processor produced low-res images (call `processor(images=...)` "
                    "with PIL inputs or pass `images_low=...` explicitly)."
                )
            n_low = int(low_res_thw[image_idx].prod().item()) // (self.low_res_spatial_merge_size ** 2)
            n_total = self.num_query_tokens + n_low
            return self.image_token * n_total
        merge_length = self.image_processor.merge_size**2
        num_image_tokens = image_inputs["image_grid_thw"][image_idx].prod() // merge_length
        return self.image_token * num_image_tokens

    def replace_video_token(self, video_inputs: dict, video_idx: int) -> str:
        merge_length = self.video_processor.merge_size**2
        num_frames = video_inputs["video_grid_thw"][video_idx][0]
        frame_seqlen = video_inputs["video_grid_thw"][video_idx][1:].prod() // merge_length
        metadata = video_inputs["video_metadata"][video_idx]
        video_placeholder = ""

        if metadata.fps is None:
            logger.warning_once(
                "Qwen3VL requires frame timestamps to construct prompts, but the `fps` of the input video could not be inferred. "
                "Probably `video_metadata` was missing from inputs and you passed pre-sampled frames. "
                "Defaulting to `fps=24`. Please provide `video_metadata` for more accurate results."
            )
        metadata.fps = 24 if metadata.fps is None else metadata.fps

        curr_timestamp = self._calculate_timestamps(
            metadata.frames_indices,
            metadata.fps,
            self.video_processor.temporal_patch_size,
        )

        for frame_idx in range(num_frames):
            curr_time = curr_timestamp[frame_idx]
            video_placeholder += f"<{curr_time:.1f} seconds>"
            video_placeholder += self.vision_start_token + "<|placeholder|>" * frame_seqlen + self.vision_end_token
        return video_placeholder

    def _get_num_multimodal_tokens(self, image_sizes=None, video_sizes=None, **kwargs):

        vision_data = {}
        if image_sizes is not None:
            images_kwargs = Qwen3VLProcessorKwargs._defaults.get("images_kwargs", {})
            images_kwargs.update(kwargs)
            merge_size = images_kwargs.get("merge_size", None) or self.image_processor.merge_size

            num_image_patches = [
                self.image_processor.get_number_of_image_patches(*image_size, images_kwargs)
                for image_size in image_sizes
            ]
            num_image_tokens = [(num_patches // merge_size**2) for num_patches in num_image_patches]

            if self.use_dual_branch:
                low_res_merge = self.low_res_spatial_merge_size
                ratio = self.low_res_downsample_ratio
                low_res_sizes = [
                    (max(1, int(round(h * ratio))), max(1, int(round(w * ratio))))
                    for h, w in image_sizes
                ]
                num_low_res_patches = [
                    self.image_processor.get_number_of_image_patches(*size, images_kwargs)
                    for size in low_res_sizes
                ]
                num_low_res_tokens = [
                    (p // (low_res_merge ** 2)) for p in num_low_res_patches
                ]
                num_image_tokens = [
                    self.num_query_tokens + n for n in num_low_res_tokens
                ]

            vision_data.update({"num_image_tokens": num_image_tokens, "num_image_patches": num_image_patches})

        if video_sizes is not None:
            videos_kwargs = Qwen3VLProcessorKwargs._defaults.get("videos_kwargs", {})
            videos_kwargs.update(kwargs)
            num_video_patches = [
                self.video_processor.get_number_of_video_patches(*video_size, videos_kwargs)
                for video_size in video_sizes
            ]
            num_video_tokens = [(num_patches // merge_size**2) for num_patches in num_video_patches]

            if self.use_dual_branch:
                low_res_merge = self.low_res_spatial_merge_size
                ratio = self.low_res_downsample_ratio
                low_res_video_sizes = [
                    (nf, max(1, int(round(h * ratio))), max(1, int(round(w * ratio))))
                    for nf, h, w in video_sizes
                ]
                num_low_res_video_patches = [
                    self.video_processor.get_number_of_video_patches(*size, videos_kwargs)
                    for size in low_res_video_sizes
                ]
                num_low_res_video_tokens = [
                    (p // (low_res_merge ** 2)) for p in num_low_res_video_patches
                ]
                num_video_tokens = [
                    self.num_query_tokens + n for n in num_low_res_video_tokens
                ]

            vision_data["num_video_tokens"] = num_video_tokens

        return MultiModalData(**vision_data)

    def __call__(
        self,
        images=None,
        text=None,
        videos=None,
        images_low=None,
        videos_low=None,
        **kwargs,
    ):
        image_kwargs = {
            k: v for k, v in kwargs.items()
            if k not in ("padding", "truncation", "max_length", "text")
        }

        if images is not None:
            images = [self._align_pil_to_divisor(img) for img in images]

        image_inputs: dict = {}
        if images is not None:
            image_inputs = self.image_processor(images=images, **image_kwargs)

        if self.use_dual_branch and images is not None and images_low is None:
            try:
                images_low = self.build_low_res_images(images, image_grid_thw=image_inputs.get("image_grid_thw"))
            except Exception as e:
                logger.warning_once(
                    f"Could not auto-generate low-res images ({e}); pass `images_low=...` "
                    "explicitly to enable the dual-branch vision pipeline."
                )
                images_low = None

        if images_low is not None:
            images_low = [self._align_pil_to_divisor(img) for img in images_low]

        if images_low is not None:
            low_res_kwargs = {
                k: v for k, v in image_kwargs.items() if k != "return_tensors"
            }
            low_res_inputs = self.image_processor(images=images_low, **low_res_kwargs)
            image_inputs["pixel_values_low"] = low_res_inputs["pixel_values"]
            image_inputs["image_grid_thw_low"] = low_res_inputs["image_grid_thw"]

        video_inputs: dict = {}
        if videos is not None:
            video_inputs = self.video_processor(videos=videos, **image_kwargs)

        if self.use_dual_branch and videos is not None and videos_low is None:
            try:
                if isinstance(videos, list) and len(videos) > 0 and isinstance(videos[0], list):
                    video_thw = video_inputs.get("video_grid_thw")
                    scales = self._compute_low_res_scales(video_thw) if video_thw is not None else None
                    videos_low = [
                        [
                            self._build_low_res_pil(f, scales[i] if scales else self.low_res_downsample_ratio)
                            for f in vid
                        ]
                        for i, vid in enumerate(videos)
                    ]
                else:
                    videos_low = self.build_low_res_images(videos)
            except Exception as e:
                logger.warning_once(
                    f"Could not auto-generate low-res videos ({e}); pass `videos_low=...` "
                    "explicitly to enable the dual-branch vision pipeline."
                )
                videos_low = None

        if videos_low is not None:
            low_res_v_kwargs = {k: v for k, v in kwargs.items() if k != "return_tensors"}
            low_res_v_inputs = self.video_processor(videos=videos_low, **low_res_v_kwargs)
            video_inputs["pixel_values_videos_low"] = low_res_v_inputs["pixel_values_videos"]
            video_inputs["video_grid_thw_low"] = low_res_v_inputs["video_grid_thw"]

        if text is None:
            return {**image_inputs, **video_inputs}

        if isinstance(text, str):
            text = [text]
        elif not isinstance(text, list):
            raise ValueError("Invalid input text. Please provide a string, or a list of strings")

        if images is not None:
            for i in range(len(text)):
                num_image_tokens = self._num_image_tokens_for(
                    image_inputs["image_grid_thw"][i]
                    if not self.use_dual_branch
                    else image_inputs["image_grid_thw_low"][i],
                    low_res=self.use_dual_branch,
                )
                text[i] = _replace_nth_occurrence(text[i], self.image_token, self.image_token * num_image_tokens, i)

        if videos is not None:
            for i in range(len(text)):
                for v_idx in range(len(video_inputs["video_grid_thw"])):
                    text[i] = text[i].replace(self.video_token, self.vision_start_token + "<|video_pad|>", 1)

        return self.tokenizer(text, **kwargs), {**image_inputs, **video_inputs}

    def post_process_image_text_to_text(
        self, generated_outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False, **kwargs
    ):
        return self.tokenizer.batch_decode(
            generated_outputs,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    @property
    def model_input_names(self):
        return super().model_input_names + ["mm_token_type_ids"]

    def _calculate_timestamps(self, indices: list[int] | np.ndarray, video_fps: float, merge_size: int = 2):
        if not isinstance(indices, list):
            indices = indices.tolist()
        if len(indices) % merge_size != 0:
            indices.extend(indices[-1] for _ in range(merge_size - len(indices) % merge_size))
        timestamps = [idx / video_fps for idx in indices]
        timestamps = [
            (timestamps[i] + timestamps[i + merge_size - 1]) / 2 for i in range(0, len(timestamps), merge_size)
        ]
        return timestamps

def _replace_nth_occurrence(text: str, needle: str, replacement: str, n: int) -> str:
    if n < 0:
        return text
    idx = -1
    start = 0
    for _ in range(n + 1):
        idx = text.find(needle, start)
        if idx == -1:
            return text
        start = idx + 1
    return text[:idx] + replacement + text[idx + len(needle):]

__all__ = ["Qwen3VLProcessor"]
