"""M4 Image-KG 检索适配层：官方图像索引 + CLIP ViT-L/14-336。

设计约束（来自 docs/M4_execution/03_耿源_检索与融合.md 和 m4.v1）：
  * 输入只有图片文件和图片检索配置；不读取问题文本、答案、历史或生成配置。
  * 索引与编码器 revision 必须不可变且可记录。
  * 只查询 Chroma 返回命中条目的 metadata，不把 5 万条 metadata 全量载入内存。
  * 官方 0.5.1 的 ``score = 1 - distance`` 即余弦相似度；``score_kind=similarity``。
  * 把近邻实体的名称和属性转成文字证据；不重写、不补造资料。
  * 不在 import 时加载 torch / chromadb / transformers，保证 ``--help`` 不下载模型。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

COLLECTION_NAME = "image_embeddings"
TEXT_TEMPLATES = ("entity_name_plus_attributes_v1",)
SCORE_KINDS = ("similarity",)


class ImageRetrievalError(RuntimeError):
    """图像检索技术故障基类。"""


class ImageConfigError(ValueError):
    """配置本身不合法，属于结构性错误。"""


class ImageIndexUnavailableError(ImageRetrievalError):
    """图像索引无法打开。"""


class ImageEncoderUnavailableError(ImageRetrievalError):
    """CLIP 编码器无法加载或推理失败。"""


class ImageDecodeError(ImageRetrievalError):
    """图片无法解码。"""


_DEFAULTS: dict[str, Any] = {
    "collection_name": COLLECTION_NAME,
    "hnsw_space_expected": "cosine",
    "score_kind": "similarity",
    "top_k": 1,
    "device": "auto",
    "text_template": "entity_name_plus_attributes_v1",
    "retry_max": 0,
}


@dataclass(frozen=True)
class ImageRetrievalConfig:
    raw: dict[str, Any]
    index_repo: str
    index_revision: str
    model_id: str
    model_revision: str
    collection_name: str
    hnsw_space_expected: str
    score_kind: str
    top_k: int
    device: str
    text_template: str
    retry_max: int

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "ImageRetrievalConfig":
        if not isinstance(config, dict):
            raise ImageConfigError("image config must be a JSON object")
        merged = {**_DEFAULTS, **config}
        for key in ("index_repo", "index_revision", "model_id", "model_revision"):
            value = merged.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ImageConfigError(f"config.image.{key} must be a nonempty string")
        for key in ("index_revision", "model_revision"):
            if merged[key].strip().lower() in {"main", "master", "latest", "head"}:
                raise ImageConfigError(f"config.image.{key} must be an immutable revision")
        if type(merged.get("top_k")) is not int or merged["top_k"] < 1:
            raise ImageConfigError("config.image.top_k must be a positive integer")
        if merged.get("text_template") not in TEXT_TEMPLATES:
            raise ImageConfigError(f"config.image.text_template must be one of {TEXT_TEMPLATES}")
        if merged.get("score_kind") not in SCORE_KINDS:
            raise ImageConfigError(f"config.image.score_kind must be one of {SCORE_KINDS}")
        if not isinstance(merged.get("retry_max"), int) or merged["retry_max"] < 0:
            raise ImageConfigError("config.image.retry_max must be a nonnegative integer")
        return cls(
            raw=dict(config),
            index_repo=merged["index_repo"].strip(),
            index_revision=merged["index_revision"].strip(),
            model_id=merged["model_id"].strip(),
            model_revision=merged["model_revision"].strip(),
            collection_name=str(merged["collection_name"]),
            hnsw_space_expected=str(merged["hnsw_space_expected"]),
            score_kind=merged["score_kind"],
            top_k=merged["top_k"],
            device=str(merged["device"]),
            text_template=merged["text_template"],
            retry_max=merged["retry_max"],
        )


@dataclass(frozen=True)
class ImageHit:
    rank: int
    doc_id: str
    text: str
    score: float | None
    image_index_id: str
    entity_name: str

    def to_doc(self) -> dict[str, Any]:
        """m4.v1 candidate/selected 文档：只保留约定的五个字段。"""
        return {
            "source": "image",
            "doc_id": self.doc_id,
            "text": self.text,
            "rank": self.rank,
            "score": None if self.score is None else round(float(self.score), 6),
        }


def _parse_json_field(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return None
    return None


def _entity_names(metadata: dict[str, Any]) -> list[str]:
    parsed = _parse_json_field(metadata.get("entities"))
    if isinstance(parsed, list):
        names = [str(item) for item in parsed if isinstance(item, (str, int, float))]
    elif isinstance(parsed, str):
        names = [parsed]
    elif isinstance(parsed, dict):
        names = [str(key) for key in parsed]
    else:
        names = []
    return [name.strip() for name in names if str(name).strip()]


def _entity_attributes(metadata: dict[str, Any]) -> dict[str, Any]:
    parsed = _parse_json_field(metadata.get("info"))
    return parsed if isinstance(parsed, dict) else {}


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "" if value is None else str(value)


def render_entity_text(entity_name: str, attributes: Any,
                       template: str = "entity_name_plus_attributes_v1") -> str:
    """把实体名称与属性转成确定性的文字证据。"""
    if template != "entity_name_plus_attributes_v1":
        raise ImageConfigError(f"unsupported image text template: {template}")
    lines = [f"Entity: {entity_name.strip()}"]
    if isinstance(attributes, dict):
        for key in attributes:
            value = attributes[key]
            rendered = _stringify(value).strip()
            if not rendered:
                continue
            lines.append(f"{key}: {rendered}")
    elif attributes is not None:
        rendered = _stringify(attributes).strip()
        if rendered:
            lines.append(f"Attributes: {rendered}")
    return "\n".join(lines).strip()


def _doc_id(index_id: str, entity_name: str) -> str:
    """稳定、可读且唯一的图像证据编号。"""
    slug = re.sub(r"[^0-9A-Za-z._-]+", "_", entity_name.strip())[:64].strip("_") or "entity"
    digest = hashlib.sha1(entity_name.strip().encode("utf-8")).hexdigest()[:8]
    return f"image:{index_id}:{slug}:{digest}"


def pick_entity(metadata: dict[str, Any]) -> tuple[str, Any] | None:
    """按 metadata 顺序选第一个有属性的实体；没有属性时退化为第一个实体名。"""
    names = _entity_names(metadata)
    attributes = _entity_attributes(metadata)
    for name in names:
        value = attributes.get(name)
        if isinstance(value, dict) and any(str(item).strip() for item in value.values()):
            return name, value
    if names:
        return names[0], attributes.get(names[0])
    # 有些行 entities 为空但 info 里有键；仍按 info 顺序取第一个。
    for name, value in attributes.items():
        if isinstance(value, dict) and any(str(item).strip() for item in value.values()):
            return str(name), value
    return None


class ImageKGRetriever:
    """只加载官方图像 Chroma 索引 + CLIP 的图像检索器。"""

    def __init__(
        self,
        config: ImageRetrievalConfig,
        index_path: str | Path,
        *,
        model_path: str | Path | None = None,
        device: str | None = None,
    ):
        self.config = config
        self.index_path = Path(index_path)
        self.model_path = Path(model_path) if model_path is not None else None
        self._device_override = device
        self._collection = None
        self._model = None
        self._processor = None
        self._torch = None
        self._device = None
        self.observed_space: str | None = None
        self.index_count: int | None = None

    # -- 生命周期 ---------------------------------------------------------
    def load(self) -> None:
        self._load_index()
        self._load_encoder()

    def close(self) -> None:
        self._model = None
        self._processor = None
        self._collection = None
        try:
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
        except Exception:
            pass

    def __enter__(self) -> "ImageKGRetriever":
        self.load()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- 内部 -------------------------------------------------------------
    def _load_index(self) -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover
            raise ImageIndexUnavailableError("未安装 chromadb") from exc
        try:
            client = chromadb.PersistentClient(path=str(self.index_path))
            self._collection = client.get_collection(name=self.config.collection_name)
        except Exception as exc:
            raise ImageIndexUnavailableError(
                f"打开图像集合 {self.config.collection_name!r} 失败: {type(exc).__name__}"
            ) from exc

        self.observed_space = self._read_space(self._collection)
        if self.observed_space and self.config.hnsw_space_expected:
            if self.observed_space != self.config.hnsw_space_expected:
                raise ImageIndexUnavailableError(
                    "图像集合距离空间与配置不符："
                    f"observed={self.observed_space!r} expected={self.config.hnsw_space_expected!r}"
                )
        try:
            self.index_count = int(self._collection.count())
        except Exception:
            self.index_count = None

    @staticmethod
    def _read_space(collection: Any) -> str | None:
        try:
            configuration = collection.configuration
            if isinstance(configuration, dict):
                hnsw = configuration.get("hnsw")
                if isinstance(hnsw, dict) and isinstance(hnsw.get("space"), str):
                    return hnsw["space"]
        except Exception:
            pass
        try:
            metadata = collection.metadata
            if isinstance(metadata, dict) and isinstance(metadata.get("hnsw:space"), str):
                return metadata["hnsw:space"]
        except Exception:
            pass
        return None

    def _load_encoder(self) -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:  # pragma: no cover
            raise ImageEncoderUnavailableError("未安装 torch / transformers") from exc
        self._torch = torch
        device = self._device_override or self.config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        source = str(self.model_path) if self.model_path is not None else self.config.model_id
        kwargs = {} if self.model_path is not None else {"revision": self.config.model_revision}
        try:
            self._model = CLIPModel.from_pretrained(source, **kwargs).to(self._device).eval()
            self._processor = CLIPProcessor.from_pretrained(source, **kwargs)
        except Exception as exc:
            raise ImageEncoderUnavailableError(
                f"加载 CLIP {source!r} 失败: {type(exc).__name__}"
            ) from exc

    def encode(self, image: Any) -> Any:
        if self._model is None or self._processor is None:
            raise ImageEncoderUnavailableError("CLIP 编码器尚未加载")
        torch = self._torch
        try:
            inputs = self._processor(images=image, return_tensors="pt")
            inputs = {key: value.to(self._device) for key, value in inputs.items()}
            with torch.no_grad():
                output = self._model.get_image_features(**inputs)
            # transformers 5 返回 BaseModelOutputWithPooling；4.x 返回 tensor。
            if torch.is_tensor(output):
                features = output
            elif getattr(output, "pooler_output", None) is not None:
                features = output.pooler_output
            elif getattr(output, "image_embeds", None) is not None:
                features = output.image_embeds
            else:  # pragma: no cover
                raise ImageEncoderUnavailableError("CLIP 输出中没有图像向量")
            features = features / features.norm(dim=-1, keepdim=True)
            return features.cpu().numpy().astype("float32")
        except ImageRetrievalError:
            raise
        except Exception as exc:
            raise ImageEncoderUnavailableError(f"CLIP 编码失败: {type(exc).__name__}") from exc

    # -- 对外 -------------------------------------------------------------
    def search(self, image_path: str | Path) -> list[ImageHit]:
        """对一张图片检索，返回按官方语义整理的 hits（可能为空）。"""
        from PIL import Image

        if self._collection is None:
            raise ImageIndexUnavailableError("图像索引尚未打开")
        try:
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
                embedding = self.encode(rgb)
        except ImageRetrievalError:
            raise
        except Exception as exc:
            raise ImageDecodeError(f"图片无法解码: {Path(image_path).name}") from exc

        try:
            result = self._collection.query(
                query_embeddings=embedding.reshape(1, -1).tolist(),
                n_results=self.config.top_k,
                include=["metadatas", "distances"],
            )
        except Exception as exc:
            raise ImageRetrievalError(f"查询图像索引失败: {type(exc).__name__}") from exc

        ids = list(result.get("ids", [[]])[0])
        distances = list(result["distances"][0]) if result.get("distances") else [None] * len(ids)
        metadatas = list(result["metadatas"][0]) if result.get("metadatas") else [{} for _ in ids]
        hits: list[ImageHit] = []
        for index_id, distance, metadata in zip(ids, distances, metadatas):
            metadata = metadata or {}
            picked = pick_entity(metadata)
            if picked is None:
                continue
            entity_name, attributes = picked
            text = render_entity_text(entity_name, attributes, self.config.text_template)
            if not text:
                continue
            score = None if distance is None else float(1.0) - float(distance)
            hits.append(
                ImageHit(
                    rank=len(hits) + 1,
                    doc_id=_doc_id(str(index_id), entity_name),
                    text=text,
                    score=score,
                    image_index_id=str(index_id),
                    entity_name=entity_name,
                )
            )
        return hits

    @property
    def index_revision(self) -> str:
        return self.config.index_revision

    @property
    def model_revision(self) -> str:
        return self.config.model_revision

    @property
    def device(self) -> str:
        return str(self._device) if self._device is not None else "unloaded"
