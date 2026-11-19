from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from backend.ml.network import PortfolioReadmeNet
from backend.ml.tokenizer import (
    ReadmeVocabulary,
    clean_readme_to_sentences,
    extract_sentence_features,
    tokenize_surface_text,
    tokenize_text,
)
from backend.ml.train import MODEL_PATH, VOCAB_PATH, train_and_save_model

STOPWORDS_XAI = {
    "para", "con", "del", "los", "las", "una", "uno", "por", "que", "como",
    "desde", "hacia", "sobre", "entre", "esta", "este", "the", "and", "for",
    "with", "from", "that", "this", "into", "using", "your", "are", "was",
}
SHORT_TECH_TOKENS = {"ia", "ai", "c#", "ar", "vr", "db", "ui", "ux", "js", "ts", "ml", "go", "3d", "2d"}


def _significant_tokens(sentence: str) -> set[str]:
    tokens = tokenize_text(sentence)
    sig = {tok for tok in tokens if len(tok) >= 4}
    return sig if sig else set(tokens)


def _compute_hybrid_similarity(
    vec_a: torch.Tensor,
    vec_b: torch.Tensor,
    tokens_a: set[str],
    tokens_b: set[str],
) -> tuple[float, float]:
    """Combina similitud coseno en el espacio latente BiLSTM (64-d) y Jaccard léxico."""
    cos_sim = float(F.cosine_similarity(vec_a.unsqueeze(0), vec_b.unsqueeze(0)).item())
    union_len = len(tokens_a | tokens_b)
    jaccard = (len(tokens_a & tokens_b) / union_len) if union_len > 0 else 0.0
    sim_hibrida = 0.5 * max(0.0, cos_sim) + 0.5 * jaccard
    return sim_hibrida, jaccard


def _extract_attention_tokens(
    selected_indices: list[int],
    sentences: list[str],
    attn_weights: torch.Tensor,
    max_seq_len: int,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Extrae los tokens superficiales con mayor peso de auto-atención (α_t) para interpretabilidad."""
    token_scores: dict[str, float] = {}
    for idx in selected_indices:
        tokens = tokenize_surface_text(sentences[idx])[:max_seq_len]
        weights = attn_weights[idx]
        for pos, tok in enumerate(tokens):
            if tok in STOPWORDS_XAI:
                continue
            if len(tok) <= 2 and tok not in SHORT_TECH_TOKENS:
                continue
            w = float(weights[pos].item())
            if w > 0.0:
                token_scores[tok] = token_scores.get(tok, 0.0) + w

    if not token_scores:
        return []

    ranked_tokens = sorted(token_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    max_w = max(w for _tok, w in ranked_tokens) or 1e-8
    return [
        {
            "token": tok,
            "peso": round(float(weight), 4),
            "importancia": round(float(weight / max_w), 4),
        }
        for tok, weight in ranked_tokens
    ]


def _pick_next_mmr_candidate(
    candidates: list[tuple[int, float]],
    selected_pool: list[int],
    context_vecs: torch.Tensor,
    sig_tokens_map: list[set[str]],
    lambda_mmr: float = 0.72,
    jaccard_cutoff: float = 0.52,
) -> tuple[int, float] | None:
    """
    Selecciona la siguiente oración maximizando Maximal Marginal Relevance (MMR):
    MMR(s_i) = λ * Score(s_i) - (1 - λ) * max_{s_j ∈ S} Sim_híbrida(s_i, s_j).
    Descarta candidatas casi duplicadas cuya similitud de Jaccard supere jaccard_cutoff.
    """
    best_idx: int | None = None
    best_mmr = float("-inf")
    best_novelty = 1.0

    for cand_idx, cand_score in candidates:
        max_sim = 0.0
        max_jacc = 0.0
        for sel_idx in selected_pool:
            sim_h, jacc = _compute_hybrid_similarity(
                context_vecs[cand_idx],
                context_vecs[sel_idx],
                sig_tokens_map[cand_idx],
                sig_tokens_map[sel_idx],
            )
            if sim_h > max_sim:
                max_sim = sim_h
            if jacc > max_jacc:
                max_jacc = jacc

        if max_jacc > jaccard_cutoff:
            continue

        mmr_val = lambda_mmr * cand_score - (1.0 - lambda_mmr) * max_sim
        if mmr_val > best_mmr:
            best_mmr = mmr_val
            best_idx = cand_idx
            best_novelty = max(0.0, min(1.0, 1.0 - max_sim))

    if best_idx is None:
        return None
    return best_idx, best_novelty


@dataclass
class PyTorchPrediction:
    descripcion: str | None
    origen: str
    puntaje_relevancia: float
    es_proyecto_portafolio: bool
    puntos_clave: list[str] = field(default_factory=list)
    palabras_atencion: list[dict[str, Any]] = field(default_factory=list)
    metricas_xai: dict[str, Any] = field(default_factory=dict)


class PyTorchReadmeAnalyzer:
    """
    Motor de inferencia en PyTorch para generar descripciones enriquecidas a partir
    del README real del repositorio (RF2) sin inventar información (Regla 6).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
            train_and_save_model(verbose=False)

        self.vocab = ReadmeVocabulary.load(VOCAB_PATH)
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        self.model = PortfolioReadmeNet(vocab_size=int(checkpoint["vocab_size"]))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def analyze_readme(
        self,
        raw_markdown: str | None,
        repo_meta: dict[str, Any],
        max_chars: int = 330,
        salience_threshold: float = 0.48,
    ) -> PyTorchPrediction:
        t0 = time.perf_counter()
        sentences = clean_readme_to_sentences(raw_markdown)
        if not sentences:
            desc_orig = (repo_meta.get("descripcion_original") or "").strip()
            if desc_orig:
                return PyTorchPrediction(
                    descripcion=None,
                    origen="original",
                    puntaje_relevancia=0.5,
                    es_proyecto_portafolio=True,
                )
            return PyTorchPrediction(
                descripcion=None,
                origen="metadatos",
                puntaje_relevancia=0.0,
                es_proyecto_portafolio=True,
            )

        token_batch = self.vocab.encode_batch(sentences)
        feats_list = [
            extract_sentence_features(sent, idx, len(sentences), repo_meta)
            for idx, sent in enumerate(sentences)
        ]
        feat_batch = torch.tensor(feats_list, dtype=torch.float32)

        with self._lock, torch.no_grad():
            sal_logits, proj_logits, attn_weights, context_vecs = self.model.forward_with_context(
                token_batch, feat_batch
            )
            sal_probs = torch.sigmoid(sal_logits).tolist()
            proj_probs = torch.sigmoid(proj_logits).tolist()

        if isinstance(sal_probs, float):
            sal_probs = [sal_probs]
        if isinstance(proj_probs, float):
            proj_probs = [proj_probs]

        score_map = {
            idx: (
                sal_p
                + (
                    0.09
                    if idx == 0 and sal_p >= salience_threshold
                    else (0.04 if idx == 1 and sal_p >= salience_threshold else 0.0)
                )
            )
            for idx, sal_p in enumerate(sal_probs)
        }
        scored = list(enumerate(zip(sentences, sal_probs, proj_probs)))
        ranked = sorted(scored, key=lambda item: score_map[item[0]], reverse=True)

        best_salience = float(ranked[0][1][1])
        avg_top_proj = sum(x[1][2] for x in ranked[: min(3, len(ranked))]) / min(3, len(ranked))

        # Filtrar oraciones que superen el umbral (descarta plantillas boilerplate como el README default de Laravel)
        sig_tokens_map = [_significant_tokens(s) for s in sentences]
        selected_indices: list[int] = []
        novelty_scores: list[float] = []
        current_len = 0

        # Primera oración del resumen: candidata #1 por relevancia neuronal
        for orig_idx, (sent, sal_p, _proj_p) in ranked:
            if sal_p >= salience_threshold:
                selected_indices.append(orig_idx)
                current_len = len(sent)
                break

        # Segunda oración del resumen mediante MMR para maximizar cobertura sin redundancia
        if selected_indices and len(selected_indices) < 2 and current_len < max_chars - 40:
            summary_candidates = [
                (orig_idx, score_map[orig_idx])
                for orig_idx, (sent, sal_p, _proj_p) in ranked
                if orig_idx not in selected_indices
                and sal_p >= salience_threshold
                and (current_len + 1 + len(sent)) <= max_chars
            ]
            picked = _pick_next_mmr_candidate(
                summary_candidates, selected_indices, context_vecs, sig_tokens_map
            )
            if picked is not None:
                pick_idx, novelty = picked
                selected_indices.append(pick_idx)
                novelty_scores.append(novelty)
                current_len += 1 + len(sentences[pick_idx])

        if not selected_indices:
            return PyTorchPrediction(
                descripcion=None,
                origen="metadatos",
                puntaje_relevancia=round(best_salience, 4),
                es_proyecto_portafolio=bool(avg_top_proj >= 0.45),
            )

        # Reconstruir en el orden narrativo original del README para lectura natural
        summary_set = set(selected_indices)
        selected_indices.sort()
        summary = " ".join(sentences[i] for i in selected_indices).strip()
        if len(summary) > max_chars:
            cut = summary[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-.")
            summary = f"{cut}..."

        # Extraer hasta 5 puntos clave técnicos adicionales evitando duplicados mediante MMR
        highlight_indices: list[int] = []
        min_hl_salience = max(0.42, salience_threshold - 0.06)
        for _ in range(5):
            used_set = summary_set | set(highlight_indices)
            hl_candidates = [
                (orig_idx, score_map[orig_idx])
                for orig_idx, (sent, sal_p, _proj_p) in ranked
                if orig_idx not in used_set
                and sal_p >= min_hl_salience
                and len(sent) >= 28
            ]
            if not hl_candidates:
                break
            picked = _pick_next_mmr_candidate(
                hl_candidates,
                list(selected_indices) + highlight_indices,
                context_vecs,
                sig_tokens_map,
            )
            if picked is None:
                break
            pick_idx, novelty = picked
            highlight_indices.append(pick_idx)
            novelty_scores.append(novelty)

        highlight_indices.sort()
        puntos_clave: list[str] = []
        for idx in highlight_indices:
            bullet = sentences[idx].strip()
            if len(bullet) > 220:
                bullet = bullet[:217].rsplit(" ", 1)[0].rstrip(",;:-.") + "..."
            puntos_clave.append(bullet)

        palabras_atencion = _extract_attention_tokens(
            selected_indices, sentences, attn_weights, self.vocab.max_seq_len
        )
        avg_novelty = (sum(novelty_scores) / len(novelty_scores)) if novelty_scores else 1.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metricas_xai = {
            "latencia_ms": round(elapsed_ms, 2),
            "oraciones_evaluadas": len(sentences),
            "oraciones_seleccionadas": len(selected_indices),
            "puntaje_saliencia_max": round(best_salience, 4),
            "probabilidad_portafolio": round(avg_top_proj, 4),
            "diversidad_mmr": round(avg_novelty, 4),
            "arquitectura": "PortfolioReadmeNet (BiLSTM + Self-Attention + MMR)",
        }

        return PyTorchPrediction(
            descripcion=summary,
            origen="pytorch-bilstm",
            puntaje_relevancia=round(best_salience, 4),
            es_proyecto_portafolio=bool(avg_top_proj >= 0.45),
            puntos_clave=puntos_clave,
            palabras_atencion=palabras_atencion,
            metricas_xai=metricas_xai,
        )


_singleton_analyzer: PyTorchReadmeAnalyzer | None = None


def get_readme_analyzer() -> PyTorchReadmeAnalyzer:
    global _singleton_analyzer
    if _singleton_analyzer is None:
        _singleton_analyzer = PyTorchReadmeAnalyzer()
    return _singleton_analyzer

