from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from backend.ml.network import PortfolioReadmeNet
from backend.ml.predictor import PyTorchReadmeAnalyzer, _significant_tokens
from backend.ml.tokenizer import (
    UNK_TOKEN,
    ReadmeVocabulary,
    clean_readme_to_sentences,
    extract_sentence_features,
    tokenize_text,
)
from backend.ml.train import (
    ARTIFACTS_DIR,
    DATASET_PATH,
    ReadmeSentenceDataset,
    set_reproducible_seed,
    train_validation_reference_model,
)

AUDIT_REPORT_PATH = ARTIFACTS_DIR / "ablation_audit_report.json"

# 24 oraciones 100% externas que no existen en dataset_readmes.json
INDEPENDENT_TEST_SET: list[dict[str, Any]] = [
    # 12 Positivas (salient=1, portfolio_project=1)
    {
        "sentence": "Plataforma web en Django y PostgreSQL para administrar expedientes médicos, agendas clínicas y facturación electrónica.",
        "pos_idx": 0,
        "total_sentences": 6,
        "lenguajes": ["Python", "HTML"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Event-driven warehouse management microservice written in Rust with Actix-web, Redis caching, and PostgreSQL persistence.",
        "pos_idx": 0,
        "total_sentences": 7,
        "lenguajes": ["Rust", "SQL"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Aplicación móvil multiplataforma en React Native para reservar canchas deportivas, dividir pagos e integrar notificaciones push.",
        "pos_idx": 0,
        "total_sentences": 6,
        "lenguajes": ["TypeScript", "JavaScript"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Automated CI pipeline scanner built in Python that audits Kubernetes manifests for privilege escalation risks.",
        "pos_idx": 0,
        "total_sentences": 8,
        "lenguajes": ["Python", "Shell"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Sistema de visión artificial con OpenCV y FastAPI capaz de detectar placas vehiculares y registrar entradas en tiempo real.",
        "pos_idx": 0,
        "total_sentences": 7,
        "lenguajes": ["Python", "JavaScript"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Interactive financial dashboard visualizing cryptocurrency order books and portfolio drawdowns with WebSocket streams.",
        "pos_idx": 0,
        "total_sentences": 7,
        "lenguajes": ["TypeScript", "React"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Integra un motor de recomendaciones híbrido basado en filtrado colaborativo y embeddings para personalizar el catálogo.",
        "pos_idx": 1,
        "total_sentences": 6,
        "lenguajes": ["Python"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Exposes GraphQL mutations and role-protected REST routes backed by Prisma ORM and automated pytest integration suites.",
        "pos_idx": 1,
        "total_sentences": 8,
        "lenguajes": ["TypeScript", "Python"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Simulador interactivo de circuitos lógicos digitales en Canvas HTML5 con exportación de tablas de verdad en tiempo real.",
        "pos_idx": 0,
        "total_sentences": 5,
        "lenguajes": ["JavaScript", "HTML"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Lightweight telemetry collector written in Go scraping Prometheus metrics across edge Linux gateways with TLS.",
        "pos_idx": 0,
        "total_sentences": 6,
        "lenguajes": ["Go"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Backend en Spring Boot y MySQL para gestionar préstamos bibliotecarios universitarios, multas automáticas y reportes Excel.",
        "pos_idx": 0,
        "total_sentences": 6,
        "lenguajes": ["Java"],
        "salient": 1,
        "portfolio_project": 1,
    },
    {
        "sentence": "Multi-tenant SaaS analytics portal built with Next.js and Supabase tracking customer retention cohorts dynamically.",
        "pos_idx": 0,
        "total_sentences": 7,
        "lenguajes": ["TypeScript"],
        "salient": 1,
        "portfolio_project": 1,
    },
    # 12 Negativas (salient=0)
    {
        "sentence": "This template provides a minimal starter configuration for SvelteKit with ESLint and Prettier preconfigured.",
        "pos_idx": 0,
        "total_sentences": 7,
        "lenguajes": ["TypeScript"],
        "salient": 0,
        "portfolio_project": 0,
    },
    {
        "sentence": "Laravel is accessible and provides robust background job processing out of the box for web development.",
        "pos_idx": 0,
        "total_sentences": 10,
        "lenguajes": ["PHP", "Blade"],
        "salient": 0,
        "portfolio_project": 0,
    },
    {
        "sentence": "Welcome to your Expo app! You can start developing by editing the files inside the app directory.",
        "pos_idx": 0,
        "total_sentences": 6,
        "lenguajes": ["TypeScript"],
        "salient": 0,
        "portfolio_project": 0,
    },
    {
        "sentence": "Ejercicios resueltos de la semana dos del curso de fundamentos de programación en consola.",
        "pos_idx": 0,
        "total_sentences": 3,
        "lenguajes": ["C"],
        "salient": 0,
        "portfolio_project": 0,
    },
    {
        "sentence": "Clona el proyecto, crea un entorno virtual de Python e instala los paquetes necesarios ejecutando pip install.",
        "pos_idx": 4,
        "total_sentences": 7,
        "lenguajes": ["Python"],
        "salient": 0,
        "portfolio_project": 1,
    },
    {
        "sentence": "Run npm run dev and open http://localhost:3000 with your browser to see the starter template result.",
        "pos_idx": 4,
        "total_sentences": 8,
        "lenguajes": ["JavaScript"],
        "salient": 0,
        "portfolio_project": 1,
    },
    {
        "sentence": "Distributed under the MIT License; consult the LICENSE document inside this folder for complete legal details.",
        "pos_idx": 7,
        "total_sentences": 8,
        "lenguajes": ["Python"],
        "salient": 0,
        "portfolio_project": 1,
    },
    {
        "sentence": "Por favor consulta el archivo .env.example y define tus credenciales de entorno antes de levantar el servidor local.",
        "pos_idx": 5,
        "total_sentences": 7,
        "lenguajes": ["Python"],
        "salient": 0,
        "portfolio_project": 1,
    },
    {
        "sentence": "Pull requests and bug reports are welcome in the issues section following our contributor code of conduct.",
        "pos_idx": 6,
        "total_sentences": 7,
        "lenguajes": ["Go"],
        "salient": 0,
        "portfolio_project": 1,
    },
    {
        "sentence": "Abre http://127.0.0.1:8000/docs en tu navegador para revisar si las variables de entorno cargaron sin errores.",
        "pos_idx": 5,
        "total_sentences": 7,
        "lenguajes": ["Python"],
        "salient": 0,
        "portfolio_project": 1,
    },
    {
        "sentence": "Práctica de laboratorio número seis sobre listas enlazadas simples y pilas dinámicas entregada en plataforma escolar.",
        "pos_idx": 0,
        "total_sentences": 2,
        "lenguajes": ["C++"],
        "salient": 0,
        "portfolio_project": 0,
    },
    {
        "sentence": "RobotoMono-Regular.woff2 and RobotoMono-Bold.woff2 webfont assets included exclusively for static fallback styles.",
        "pos_idx": 0,
        "total_sentences": 3,
        "lenguajes": ["CSS"],
        "salient": 0,
        "portfolio_project": 0,
    },
]

MMR_REDUNDANCY_READMES: list[dict[str, Any]] = [
    {
        "name": "rag-assistant",
        "meta": {"nombre": "rag-assistant", "lenguajes": ["Python", "JavaScript"], "topics": ["fastapi", "pgvector"]},
        "markdown": """
        # RAG Assistant
        Plataforma web en FastAPI y PostgreSQL con pgvector para búsqueda semántica sobre documentación técnica empresarial.
        Plataforma web en FastAPI y PostgreSQL con pgvector diseñada para búsqueda semántica de documentación técnica empresarial.
        Integra autenticación JWT, panel interactivo con gráficas dinámicas en tiempo real y exportación de reportes PDF.
        Incluye pipeline automatizado con PyTorch para indexación incremental y verificación continua mediante pytest.
        """,
    },
    {
        "name": "iot-telemetry",
        "meta": {"nombre": "iot-telemetry", "lenguajes": ["Go", "Python"], "topics": ["mqtt", "iot"]},
        "markdown": """
        # IoT Telemetry
        Distributed IoT telemetry broker built with Go and MQTT to ingest sensor streams into TimescaleDB in real time.
        Distributed IoT telemetry broker developed in Go and MQTT that ingests industrial sensor streams into TimescaleDB in real time.
        Exposes a responsive monitoring dashboard with live anomaly alerts, historical aggregations, and containerized Docker builds.
        Provides role-based access control, TLS encryption for edge devices, and automated health checks on REST endpoints.
        """,
    },
    {
        "name": "school-maui",
        "meta": {"nombre": "school-maui", "lenguajes": ["C#", "SQL"], "topics": ["maui", "sqlite"]},
        "markdown": """
        # Control Escolar MAUI
        Aplicación móvil multiplataforma construida en .NET MAUI y C# para control escolar, asistencia y calificaciones con SQLite.
        Aplicación móvil multiplataforma desarrollada en .NET MAUI y C# para gestión escolar, asistencias y calificaciones con SQLite.
        Cuenta con sincronización offline-first mediante API REST, generación automática de boletas y panel administrativo por roles.
        Integra pruebas automatizadas de lógica de negocio y arquitectura desacoplada bajo el patrón MVVM.
        """,
    },
    {
        "name": "ecommerce-api",
        "meta": {"nombre": "ecommerce-api", "lenguajes": ["TypeScript", "Python"], "topics": ["fastapi", "react"]},
        "markdown": """
        # E-Commerce API
        Plataforma de comercio electrónico en FastAPI y React con carrito persistente y catálogo filtrable.
        Plataforma web de comercio electrónico en FastAPI y React con carrito de compras y catálogo filtrable.
        Implementa pasarela de pagos con webhooks seguros, autenticación JWT y panel de inventario en PostgreSQL.
        Automatiza pruebas de integración con pytest y despliega contenedores replicables mediante Docker.
        """,
    },
    {
        "name": "cyber-ids",
        "meta": {"nombre": "cyber-ids", "lenguajes": ["Python"], "topics": ["security", "pytorch"]},
        "markdown": """
        # Cyber IDS
        Network intrusion detection system built in Python using Scapy and neural classifiers for packet inspection.
        Network intrusion detection platform written in Python using Scapy and neural networks for packet inspection.
        Provides real-time alerting dashboards with Prometheus metrics export and encrypted incident audit logs.
        Supports automated PCAP replay benchmarking and rule-based firewall quarantine hooks on Linux gateways.
        """,
    },
    {
        "name": "telemed-webrtc",
        "meta": {"nombre": "telemed-webrtc", "lenguajes": ["TypeScript", "JavaScript"], "topics": ["webrtc", "fhir"]},
        "markdown": """
        # Telemed WebRTC
        Plataforma de telemedicina en TypeScript con videollamadas cifradas WebRTC y expediente clínico electrónico.
        Plataforma web de telemedicina en TypeScript con videollamadas cifradas WebRTC y expediente clínico digital.
        Integra interoperabilidad con estándares HL7 FHIR, firma digital de recetas y agenda médica en tiempo real.
        Incluye almacenamiento encriptado en Supabase y control granular de permisos clínicos por especialidad.
        """,
    },
]


def _mean_std(values: list[float], ddof: int = 1) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    mean_v = sum(values) / len(values)
    denom = max(len(values) - ddof, 1)
    var_v = sum((v - mean_v) ** 2 for v in values) / denom
    return {"mean": round(mean_v, 4), "std": round(math.sqrt(var_v), 4)}


def _compute_binary_metrics(y_true: list[int], y_prob: list[float], threshold: float = 0.5) -> dict[str, float]:
    tp = fp = fn = tn = 0
    for yt, yp in zip(y_true, y_prob):
        pred = 1 if yp >= threshold else 0
        if pred == 1 and yt == 1:
            tp += 1
        elif pred == 1 and yt == 0:
            fp += 1
        elif pred == 0 and yt == 1:
            fn += 1
        else:
            tn += 1
    total = max(len(y_true), 1)
    acc = (tp + tn) / total
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _forward_variant(
    model: PortfolioReadmeNet,
    tok_ids: torch.Tensor,
    feats: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Despacha las 4 variantes del estudio de ablación compartiendo la misma base de entrenamiento."""
    if mode == "no_struct":
        feats = torch.zeros_like(feats)
        sal_logits, proj_logits, _ = model(tok_ids, feats)
        return sal_logits, proj_logits

    if mode == "only_struct":
        tok_ids = torch.zeros_like(tok_ids)
        sal_logits, proj_logits, _ = model(tok_ids, feats)
        return sal_logits, proj_logits

    if mode == "mean_pool":
        mask = (tok_ids != 0).float().unsqueeze(-1)
        emb = model.embed_drop(model.embedding(tok_ids)) if model.training else model.embedding(tok_ids)
        lstm_out, _ = model.bilstm(emb)
        text_vec = (lstm_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        feat_vec = model.feature_branch(feats)
        fused = model.shared_fusion(torch.cat([text_vec, feat_vec], dim=-1))
        return model.salience_head(fused).squeeze(-1), model.project_head(fused).squeeze(-1)

    sal_logits, proj_logits, _ = model(tok_ids, feats)
    return sal_logits, proj_logits


def _train_and_eval_split(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    vocab: ReadmeVocabulary,
    *,
    mode: str = "full",
    epochs: int = 35,
    batch_size: int = 8,
    learning_rate: float = 2e-3,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Entrena un modelo limpio sobre una partición y devuelve las métricas y predicciones en el mejor checkpoint."""
    set_reproducible_seed(seed)
    train_ds = ReadmeSentenceDataset(train_records, vocab)
    val_ds = ReadmeSentenceDataset(val_records, vocab)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PortfolioReadmeNet(vocab_size=vocab.size)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_metrics: dict[str, Any] = {}
    best_probs: list[float] = []
    unk_id = vocab.token_to_idx[UNK_TOKEN]

    for epoch in range(1, epochs + 1):
        model.train()
        for tok_ids, feats, y_sal, y_proj in train_loader:
            optimizer.zero_grad()
            sal_logits, proj_logits = _forward_variant(model, tok_ids, feats, mode)
            loss = criterion(sal_logits, y_sal) + 0.5 * criterion(proj_logits, y_proj)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_loss = 0.0
        val_total = 0
        epoch_sal_true: list[int] = []
        epoch_sal_probs: list[float] = []
        val_correct_proj = 0

        with torch.no_grad():
            for tok_ids, feats, y_sal, y_proj in val_loader:
                sal_logits, proj_logits = _forward_variant(model, tok_ids, feats, mode)
                loss = criterion(sal_logits, y_sal) + 0.5 * criterion(proj_logits, y_proj)
                val_loss += float(loss.item()) * tok_ids.size(0)
                probs = torch.sigmoid(sal_logits).tolist()
                if isinstance(probs, float):
                    probs = [probs]
                epoch_sal_probs.extend(float(p) for p in probs)
                epoch_sal_true.extend(int(y) for y in y_sal.tolist())

                pred_proj = (torch.sigmoid(proj_logits) >= 0.5).float()
                val_correct_proj += int((pred_proj == y_proj).sum().item())
                val_total += tok_ids.size(0)

        avg_val_loss = val_loss / max(val_total, 1)
        sal_m = _compute_binary_metrics(epoch_sal_true, epoch_sal_probs)
        val_proj_acc = val_correct_proj / max(val_total, 1)

        if avg_val_loss <= best_val_loss:
            best_val_loss = avg_val_loss
            best_probs = epoch_sal_probs
            best_metrics = {
                "best_epoch": epoch,
                "val_loss": round(avg_val_loss, 4),
                "val_salience_acc": sal_m["accuracy"],
                "val_salience_precision": sal_m["precision"],
                "val_salience_recall": sal_m["recall"],
                "val_salience_f1": sal_m["f1"],
                "val_project_acc": round(val_proj_acc, 4),
            }

    predictions: list[dict[str, Any]] = []
    for rec, prob in zip(val_records, best_probs):
        tokens = tokenize_text(rec["sentence"])
        oov_count = sum(1 for tok in tokens if vocab.token_to_idx.get(tok, unk_id) == unk_id)
        oov_ratio = oov_count / max(len(tokens), 1)
        predictions.append(
            {
                "sentence": rec["sentence"],
                "pos_idx": int(rec.get("pos_idx", 0)),
                "total_sentences": int(rec.get("total_sentences", 5)),
                "lenguajes": rec.get("lenguajes", []),
                "true_salient": int(rec["salient"]),
                "pred_salient": 1 if prob >= 0.5 else 0,
                "prob_salient": round(prob, 4),
                "oov_ratio": round(oov_ratio, 4),
            }
        )
    return best_metrics, predictions


def _diagnose_error(item: dict[str, Any], feats: list[float]) -> str:
    if item["true_salient"] == 1:
        if item["oov_ratio"] >= 0.35:
            return "alta_tasa_oov_sin_keywords"
        if feats[2] == 0.0 and item["pos_idx"] > 0:
            return "oracion_secundaria_con_bajo_traslape_de_stack"
        return "vocabulario_poco_frecuente_en_pliegue"
    if feats[4] == 0.0 and item["pos_idx"] == 0:
        return "oracion_introductoria_escolar_sin_patron_boilerplate"
    return "ruido_administrativo_con_vocabulario_tecnico"


def _collect_oos_errors(preds: list[dict[str, Any]], fold_num: int) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for p in preds:
        if p["pred_salient"] != p["true_salient"]:
            feats = extract_sentence_features(
                p["sentence"],
                p["pos_idx"],
                p["total_sentences"],
                {"lenguajes": p["lenguajes"]},
            )
            error_type = "falso_negativo" if p["true_salient"] == 1 else "falso_positivo"
            errors.append(
                {
                    "fold": fold_num,
                    "tipo": error_type,
                    "true_salient": p["true_salient"],
                    "pred_salient": p["pred_salient"],
                    "prob_salient": p["prob_salient"],
                    "oov_ratio": p["oov_ratio"],
                    "diagnostico": _diagnose_error(p, feats),
                    "sentence": p["sentence"],
                }
            )
    return errors


def _aggregate_fold_metrics(fold_results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return {
        key: _mean_std([float(f[key]) for f in fold_results])
        for key in (
            "val_loss",
            "val_salience_acc",
            "val_salience_precision",
            "val_salience_recall",
            "val_salience_f1",
            "val_project_acc",
        )
    }


def _run_stratified_5fold_cv(
    records: list[dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    set_reproducible_seed(seed)
    positives = [r for r in records if int(r["salient"]) == 1]
    negatives = [r for r in records if int(r["salient"]) == 0]
    random.shuffle(positives)
    random.shuffle(negatives)

    k = 5
    pos_folds = [positives[i::k] for i in range(k)]
    neg_folds = [negatives[i::k] for i in range(k)]

    fold_results: list[dict[str, Any]] = []
    misclassified: list[dict[str, Any]] = []

    for fold_idx in range(k):
        val_fold = pos_folds[fold_idx] + neg_folds[fold_idx]
        train_fold = [
            item
            for j in range(k)
            if j != fold_idx
            for item in (pos_folds[j] + neg_folds[j])
        ]
        random.shuffle(train_fold)

        fold_vocab = ReadmeVocabulary.build_from_texts([r["sentence"] for r in train_fold])
        m, preds = _train_and_eval_split(
            train_fold,
            val_fold,
            fold_vocab,
            mode="full",
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
        )
        m["fold"] = fold_idx + 1
        m["val_size"] = len(val_fold)
        fold_results.append(m)
        misclassified.extend(_collect_oos_errors(preds, fold_idx + 1))

    summary = {
        "k_folds": k,
        "total_evaluated_oos": sum(f["val_size"] for f in fold_results),
        "folds": fold_results,
        "aggregate": _aggregate_fold_metrics(fold_results),
    }
    return summary, misclassified


def _run_stratified_group_5fold_cv(
    records: list[dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evalúa generalización agrupando estrictamente por repo_id para eliminar fuga intra-README."""
    groups = [str(r.get("repo_id") or f"row_{idx}") for idx, r in enumerate(records)]
    y = [int(r["salient"]) for r in records]
    sgkf = StratifiedGroupKFold(n_splits=5)

    group_labels: dict[str, set[int]] = {}
    for gid, label in zip(groups, y):
        group_labels.setdefault(gid, set()).add(label)
    mixed_label_groups = sum(1 for s in group_labels.values() if s == {0, 1})
    pure_positive_groups = sum(1 for s in group_labels.values() if s == {1})
    pure_negative_groups = sum(1 for s in group_labels.values() if s == {0})

    fold_results: list[dict[str, Any]] = []
    misclassified: list[dict[str, Any]] = []
    max_group_overlap = 0

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(records, y, groups)):
        train_fold = [records[i] for i in tr_idx]
        val_fold = [records[i] for i in va_idx]
        train_groups = {groups[i] for i in tr_idx}
        val_groups = {groups[i] for i in va_idx}
        overlap = len(train_groups & val_groups)
        max_group_overlap = max(max_group_overlap, overlap)

        fold_vocab = ReadmeVocabulary.build_from_texts([r["sentence"] for r in train_fold])

        m, preds = _train_and_eval_split(
            train_fold,
            val_fold,
            fold_vocab,
            mode="full",
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
        )
        m["fold"] = fold_idx + 1
        m["val_size"] = len(val_fold)
        m["pos_count"] = sum(int(r["salient"]) for r in val_fold)
        m["neg_count"] = len(val_fold) - m["pos_count"]
        m["unique_groups"] = len(val_groups)
        m["group_overlap_with_train"] = overlap
        fold_results.append(m)
        misclassified.extend(_collect_oos_errors(preds, fold_idx + 1))

    summary = {
        "k_folds": 5,
        "unique_repo_groups": len(set(groups)),
        "mixed_label_groups": mixed_label_groups,
        "pure_positive_groups": pure_positive_groups,
        "pure_negative_groups": pure_negative_groups,
        "group_overlap_across_folds": max_group_overlap,
        "total_evaluated_oos": sum(f["val_size"] for f in fold_results),
        "folds": fold_results,
        "aggregate": _aggregate_fold_metrics(fold_results),
    }
    return summary, misclassified


def _run_multi_seed_attention_vs_mean_pool(
    records: list[dict[str, Any]],
    *,
    seeds: list[int] | None = None,
    epochs: int = 35,
    batch_size: int = 8,
    learning_rate: float = 2e-3,
) -> dict[str, Any]:
    """Compara SelfAttentionPooling (full) vs Mean Pooling bajo múltiples semillas y particiones idénticas sin fuga de vocabulario."""
    eval_seeds = seeds or [42, 7, 123, 256, 999]
    per_seed: list[dict[str, Any]] = []
    full_f1s: list[float] = []
    mean_f1s: list[float] = []
    full_losses: list[float] = []
    mean_losses: list[float] = []

    for s in eval_seeds:
        set_reproducible_seed(s)
        positives = [r for r in records if int(r["salient"]) == 1]
        negatives = [r for r in records if int(r["salient"]) == 0]
        random.shuffle(positives)
        random.shuffle(negatives)

        p_split = max(1, int(len(positives) * 0.8))
        n_split = max(1, int(len(negatives) * 0.8))
        train_records = positives[:p_split] + negatives[:n_split]
        val_records = positives[p_split:] + negatives[n_split:]
        random.shuffle(train_records)

        train_vocab = ReadmeVocabulary.build_from_texts([r["sentence"] for r in train_records])
        m_full, _ = _train_and_eval_split(
            train_records, val_records, train_vocab, mode="full",
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=s,
        )
        m_mean, _ = _train_and_eval_split(
            train_records, val_records, train_vocab, mode="mean_pool",
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=s,
        )

        full_f1s.append(m_full["val_salience_f1"])
        mean_f1s.append(m_mean["val_salience_f1"])
        full_losses.append(m_full["val_loss"])
        mean_losses.append(m_mean["val_loss"])
        per_seed.append(
            {
                "seed": s,
                "full_f1": m_full["val_salience_f1"],
                "full_loss": m_full["val_loss"],
                "mean_pool_f1": m_mean["val_salience_f1"],
                "mean_pool_loss": m_mean["val_loss"],
                "delta_f1_full_minus_mean": round(m_full["val_salience_f1"] - m_mean["val_salience_f1"], 4),
            }
        )

    delta_f1s = [round(f1_full - f1_mean, 4) for f1_full, f1_mean in zip(full_f1s, mean_f1s)]

    return {
        "seeds_evaluated": eval_seeds,
        "per_seed": per_seed,
        "full_f1_stats": _mean_std(full_f1s),
        "full_loss_stats": _mean_std(full_losses),
        "mean_pool_f1_stats": _mean_std(mean_f1s),
        "mean_pool_loss_stats": _mean_std(mean_losses),
        "delta_f1_stats": _mean_std(delta_f1s),
    }


def _compute_mean_oov(sentences: list[str], vocab: ReadmeVocabulary, *, stem: bool) -> float:
    unk_id = vocab.token_to_idx[UNK_TOKEN]
    ratios: list[float] = []
    for sent in sentences:
        toks = tokenize_text(sent, stem=stem)
        oov_cnt = sum(1 for tok in toks if vocab.token_to_idx.get(tok, unk_id) == unk_id)
        ratios.append(oov_cnt / max(len(toks), 1))
    return sum(ratios) / max(len(ratios), 1)


def _run_stemming_oov_comparison(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mide la tasa de palabras desconocidas (<UNK>) antes (stem=False) y después (stem=True) del stemmer ES/EN."""
    groups = [str(r.get("repo_id") or f"row_{idx}") for idx, r in enumerate(records)]
    y = [int(r["salient"]) for r in records]
    sgkf = StratifiedGroupKFold(n_splits=5)

    oov_before_folds: list[float] = []
    oov_after_folds: list[float] = []
    for tr_idx, va_idx in sgkf.split(records, y, groups):
        tr_sents = [records[i]["sentence"] for i in tr_idx]
        va_sents = [records[i]["sentence"] for i in va_idx]
        v_raw = ReadmeVocabulary.build_from_texts(tr_sents, stem=False)
        v_stem = ReadmeVocabulary.build_from_texts(tr_sents, stem=True)
        oov_before_folds.append(_compute_mean_oov(va_sents, v_raw, stem=False))
        oov_after_folds.append(_compute_mean_oov(va_sents, v_stem, stem=True))

    fold_before = sum(oov_before_folds) / len(oov_before_folds)
    fold_after = sum(oov_after_folds) / len(oov_after_folds)

    all_sents = [r["sentence"] for r in records]
    holdout_sents = [item["sentence"] for item in INDEPENDENT_TEST_SET]
    v_full_raw = ReadmeVocabulary.build_from_texts(all_sents, stem=False)
    v_full_stem = ReadmeVocabulary.build_from_texts(all_sents, stem=True)
    ho_before = _compute_mean_oov(holdout_sents, v_full_raw, stem=False)
    ho_after = _compute_mean_oov(holdout_sents, v_full_stem, stem=True)

    return {
        "vocab_size_without_stemming": v_full_raw.size,
        "vocab_size_with_stemming": v_full_stem.size,
        "five_fold_oov_before": round(fold_before, 4),
        "five_fold_oov_after": round(fold_after, 4),
        "five_fold_oov_reduction": round(fold_before - fold_after, 4),
        "holdout_oov_before": round(ho_before, 4),
        "holdout_oov_after": round(ho_after, 4),
        "holdout_oov_reduction": round(ho_before - ho_after, 4),
    }


def _run_ablation_study(
    records: list[dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    positives = [r for r in records if int(r["salient"]) == 1]
    negatives = [r for r in records if int(r["salient"]) == 0]
    random.shuffle(positives)
    random.shuffle(negatives)

    p_split = max(1, int(len(positives) * 0.8))
    n_split = max(1, int(len(negatives) * 0.8))
    train_records = positives[:p_split] + negatives[:n_split]
    val_records = positives[p_split:] + negatives[n_split:]
    random.shuffle(train_records)

    vocab = ReadmeVocabulary.build_from_texts([r["sentence"] for r in train_records])
    variants = ["full", "no_struct", "only_struct", "mean_pool"]
    results: dict[str, Any] = {}

    for mode in variants:
        m, _ = _train_and_eval_split(
            train_records,
            val_records,
            vocab,
            mode=mode,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
        )
        results[mode] = m

    full_f1 = results["full"]["val_salience_f1"]
    full_loss = results["full"]["val_loss"]
    for mode, stats in results.items():
        stats["delta_f1_vs_full"] = round(stats["val_salience_f1"] - full_f1, 4)
        stats["delta_loss_vs_full"] = round(stats["val_loss"] - full_loss, 4)

    return {
        "split": {"train_size": len(train_records), "val_size": len(val_records), "seed": seed},
        "variants": results,
    }


PROVEN_ORIGIN_GROUPS = {
    "repo_dancelabo",
    "repo_toros_analytics",
    "repo_postgis_vial",
    "repo_portafolio_nlp",
    "repo_laravel_tpl",
    "repo_nextjs_tpl",
    "repo_expo_tpl",
    "repo_vite_tpl",
    "repo_fonts_tpl",
    "repo_cra_tpl",
    "repo_nestjs_tpl",
    "repo_angular_tpl",
    "repo_svelte_tpl",
    "repo_astro_tpl",
    "repo_springboot_tpl",
    "repo_android_wizard_tpl",
}


def _audit_repo_id_provenance(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Clasifica los grupos repo_id según el grado de comprobación documental de su procedencia."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        gid = str(rec.get("repo_id") or f"row_{idx}")
        grouped.setdefault(gid, []).append(rec)

    tiers: dict[str, dict[str, Any]] = {
        "comprobada_mismo_readme_o_plantilla_oficial": {"groups": 0, "records": 0, "repo_ids": []},
        "unitaria_sin_riesgo_de_fusion": {"groups": 0, "records": 0, "repo_ids": []},
        "emparejada_por_compatibilidad_de_stack": {"groups": 0, "records": 0, "repo_ids": []},
    }

    for gid in sorted(grouped):
        items = grouped[gid]
        labels = {int(r["salient"]) for r in items}
        if gid in PROVEN_ORIGIN_GROUPS:
            tier_key = "comprobada_mismo_readme_o_plantilla_oficial"
        elif labels == {0, 1}:
            tier_key = "emparejada_por_compatibilidad_de_stack"
        else:
            tier_key = "unitaria_sin_riesgo_de_fusion"

        tiers[tier_key]["groups"] += 1
        tiers[tier_key]["records"] += len(items)
        tiers[tier_key]["repo_ids"].append(gid)

    return {
        "total_groups": len(grouped),
        "total_records": len(records),
        "tiers": tiers,
    }


def _evaluate_independent_benchmark(
    analyzer: PyTorchReadmeAnalyzer,
    val_ref_model: PortfolioReadmeNet,
    val_ref_vocab: ReadmeVocabulary,
) -> tuple[dict[str, Any], dict[str, float]]:
    sentences = [item["sentence"] for item in INDEPENDENT_TEST_SET]
    feats_batch = torch.tensor(
        [
            extract_sentence_features(
                item["sentence"],
                item["pos_idx"],
                item["total_sentences"],
                {"lenguajes": item["lenguajes"]},
            )
            for item in INDEPENDENT_TEST_SET
        ],
        dtype=torch.float32,
    )

    prod_token_batch = analyzer.vocab.encode_batch(sentences)
    with analyzer._lock, torch.no_grad():
        sal_logits, proj_logits, _attn, ctx_vecs = analyzer.model.forward_with_context(
            prod_token_batch, feats_batch
        )
        sal_probs = [float(p) for p in torch.sigmoid(sal_logits).tolist()]
        proj_probs = [float(p) for p in torch.sigmoid(proj_logits).tolist()]

    val_token_batch = val_ref_vocab.encode_batch(sentences)
    with torch.no_grad():
        val_sal_logits, val_proj_logits, _v_attn, _v_ctx = val_ref_model.forward_with_context(
            val_token_batch, feats_batch
        )
        val_sal_probs = [float(p) for p in torch.sigmoid(val_sal_logits).tolist()]
        val_proj_probs = [float(p) for p in torch.sigmoid(val_proj_logits).tolist()]

    y_true = [int(item["salient"]) for item in INDEPENDENT_TEST_SET]
    sal_metrics = _compute_binary_metrics(y_true, sal_probs, threshold=0.5)
    val_sal_metrics = _compute_binary_metrics(y_true, val_sal_probs, threshold=0.5)
    proj_true = [int(item["portfolio_project"]) for item in INDEPENDENT_TEST_SET]
    proj_acc = sum(1 for yt, yp in zip(proj_true, proj_probs) if (1 if yp >= 0.5 else 0) == yt) / len(proj_true)
    val_proj_acc = sum(1 for yt, yp in zip(proj_true, val_proj_probs) if (1 if yp >= 0.5 else 0) == yt) / len(proj_true)

    def _collect_bench_errors(probs: list[float]) -> list[dict[str, Any]]:
        err_list = []
        for item, prob in zip(INDEPENDENT_TEST_SET, probs):
            pred = 1 if prob >= 0.5 else 0
            if pred != int(item["salient"]):
                err_list.append(
                    {
                        "sentence": item["sentence"],
                        "true_salient": int(item["salient"]),
                        "prob_salient": round(prob, 4),
                    }
                )
        return err_list

    errors = _collect_bench_errors(sal_probs)
    val_errors = _collect_bench_errors(val_sal_probs)

    # Verificar distribución de similitud coseno L2-normalizada en vectores de 64 dimensiones
    cos_vals: list[float] = []
    n_vec = ctx_vecs.size(0)
    for i in range(n_vec):
        for j in range(i + 1, n_vec):
            cos_vals.append(float(F.cosine_similarity(ctx_vecs[i].unsqueeze(0), ctx_vecs[j].unsqueeze(0)).item()))

    cos_stats = _mean_std(cos_vals)
    latent_check = {
        "pairs_evaluated": len(cos_vals),
        "vector_dim": int(ctx_vecs.size(1)),
        "min_cosine": round(min(cos_vals), 4),
        "mean_cosine": cos_stats["mean"],
        "max_cosine": round(max(cos_vals), 4),
        "std_cosine": cos_stats["std"],
    }

    # Evaluación cuantitativa de reducción de redundancia MMR vs selección greedy sin MMR
    greedy_max_jaccard: list[float] = []
    mmr_max_jaccard: list[float] = []
    cases: list[dict[str, Any]] = []

    for case in MMR_REDUNDANCY_READMES:
        sents = clean_readme_to_sentences(case["markdown"])
        tb = analyzer.vocab.encode_batch(sents)
        fb = torch.tensor(
            [extract_sentence_features(s, i, len(sents), case["meta"]) for i, s in enumerate(sents)],
            dtype=torch.float32,
        )
        with analyzer._lock, torch.no_grad():
            sl, _, _, _ = analyzer.model.forward_with_context(tb, fb)
            sp = [float(x) for x in torch.sigmoid(sl).tolist()]
        # Usar el mismo puntaje posicional y filtros reales de predictor.py para el baseline greedy sin MMR
        salience_threshold = 0.48
        max_chars = 330
        greedy_scores = [
            p + (0.09 if idx == 0 and p >= salience_threshold else (0.04 if idx == 1 and p >= salience_threshold else 0.0))
            for idx, p in enumerate(sp)
        ]
        ranked_indices = sorted(range(len(sents)), key=lambda i: greedy_scores[i], reverse=True)
        greedy_indices: list[int] = []
        current_len = 0
        for idx in ranked_indices:
            if sp[idx] >= salience_threshold:
                greedy_indices.append(idx)
                current_len = len(sents[idx])
                break
        if greedy_indices and current_len < max_chars - 40:
            for idx in ranked_indices:
                if (
                    idx not in greedy_indices
                    and sp[idx] >= salience_threshold
                    and (current_len + 1 + len(sents[idx])) <= max_chars
                ):
                    greedy_indices.append(idx)
                    break

        if len(greedy_indices) >= 2:
            g_tok_a = _significant_tokens(sents[greedy_indices[0]])
            g_tok_b = _significant_tokens(sents[greedy_indices[1]])
            greedy_jacc = len(g_tok_a & g_tok_b) / max(len(g_tok_a | g_tok_b), 1)
        else:
            greedy_jacc = 0.0
        greedy_max_jaccard.append(greedy_jacc)

        pred = analyzer.analyze_readme(case["markdown"], case["meta"], max_chars=330)
        selected_summary_sents = [s for s in sents if s in (pred.descripcion or "")]
        if len(selected_summary_sents) >= 2:
            m_a = _significant_tokens(selected_summary_sents[0])
            m_b = _significant_tokens(selected_summary_sents[1])
            mmr_jacc = len(m_a & m_b) / max(len(m_a | m_b), 1)
        else:
            mmr_jacc = 0.0
        mmr_max_jaccard.append(mmr_jacc)
        cases.append(
            {
                "name": case["name"],
                "greedy_jaccard": round(greedy_jacc, 4),
                "mmr_jaccard": round(mmr_jacc, 4),
                "mmr_selected_count": len(selected_summary_sents),
                "preserved_complementary_sentence": len(selected_summary_sents) >= 2,
            }
        )

    avg_greedy_jacc = sum(greedy_max_jaccard) / len(greedy_max_jaccard)
    avg_mmr_jacc = sum(mmr_max_jaccard) / len(mmr_max_jaccard)

    benchmark_report = {
        "holdout_size": len(INDEPENDENT_TEST_SET),
        "blind_status": "external_sanity_benchmark_post_inspection",
        "salience_metrics": sal_metrics,
        "production_checkpoint_metrics": {
            "vocab_size": analyzer.vocab.size,
            "salience_metrics": sal_metrics,
            "project_accuracy": round(proj_acc, 4),
            "errors": errors,
        },
        "validation_checkpoint_metrics": {
            "vocab_size": val_ref_vocab.size,
            "salience_metrics": val_sal_metrics,
            "project_accuracy": round(val_proj_acc, 4),
            "errors": val_errors,
        },
        "project_accuracy": round(proj_acc, 4),
        "holdout_errors": errors,
        "mmr_redundancy_eval": {
            "avg_max_jaccard_without_mmr": round(avg_greedy_jacc, 4),
            "avg_max_jaccard_with_mmr": round(avg_mmr_jacc, 4),
            "redundancy_reduction": round(avg_greedy_jacc - avg_mmr_jacc, 4),
            "all_cases_preserved_second_sentence": all(c["preserved_complementary_sentence"] for c in cases),
            "cases": cases,
        },
    }
    return benchmark_report, latent_check


def run_experimental_audit(
    epochs: int = 35,
    batch_size: int = 8,
    learning_rate: float = 2e-3,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Ejecuta la auditoría experimental completa (StratifiedGroupKFold, Multi-Semilla, Stemming OOV, Ablation y Hold-Out)."""
    records: list[dict[str, Any]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    provenance_audit = _audit_repo_id_provenance(records)
    group_cv_summary, group_misclassified = _run_stratified_group_5fold_cv(
        records, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed
    )
    cv_summary, _ = _run_stratified_5fold_cv(
        records, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed
    )
    multi_seed = _run_multi_seed_attention_vs_mean_pool(
        records, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
    )
    stemming_oov = _run_stemming_oov_comparison(records)
    ablation = _run_ablation_study(
        records, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed
    )

    analyzer = PyTorchReadmeAnalyzer()
    val_ref_model, val_ref_vocab, _val_best, _val_final = train_validation_reference_model(
        records, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed, verbose=False
    )
    benchmark, latent_check = _evaluate_independent_benchmark(analyzer, val_ref_model, val_ref_vocab)

    diag_counts: dict[str, int] = {}
    for err in group_misclassified:
        d = err["diagnostico"]
        diag_counts[d] = diag_counts.get(d, 0) + 1

    report = {
        "dataset_size": len(records),
        "repo_id_provenance_audit": provenance_audit,
        "stratified_group_5fold_cv": group_cv_summary,
        "stratified_5fold_cv": cv_summary,
        "multi_seed_attention_vs_mean_pool": multi_seed,
        "morphological_stemming_ablation": stemming_oov,
        "ablation_study": ablation,
        "error_analysis": {
            "evaluation_source": "stratified_group_5fold_cv",
            "total_oos_errors": len(group_misclassified),
            "false_positives": sum(1 for e in group_misclassified if e["tipo"] == "falso_positivo"),
            "false_negatives": sum(1 for e in group_misclassified if e["tipo"] == "falso_negativo"),
            "diagnosis_breakdown": diag_counts,
            "misclassified_samples": group_misclassified,
        },
        "independent_benchmark": benchmark,
        "latent_space_check": latent_check,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        g_agg = group_cv_summary["aggregate"]
        print("=== SEGUNDA AUDITORIA EXPERIMENTAL PORTFOLIOREADMENET V2 ===")
        print(
            f"StratifiedGroupKFold (K=5, grupos={group_cv_summary['unique_repo_groups']}): "
            f"F1={g_agg['val_salience_f1']['mean']*100:.2f}% ± {g_agg['val_salience_f1']['std']*100:.2f}% | "
            f"Acc={g_agg['val_salience_acc']['mean']*100:.2f}% | Loss={g_agg['val_loss']['mean']:.4f}"
        )
        print(
            f"Multi-Semilla (5 seeds): FULL F1={multi_seed['full_f1_stats']['mean']*100:.2f}% ± {multi_seed['full_f1_stats']['std']*100:.2f}% | "
            f"MEAN F1={multi_seed['mean_pool_f1_stats']['mean']*100:.2f}% ± {multi_seed['mean_pool_f1_stats']['std']*100:.2f}%"
        )
        print(
            f"Stemming OOV: 5-Fold {stemming_oov['five_fold_oov_before']*100:.2f}% -> {stemming_oov['five_fold_oov_after']*100:.2f}% | "
            f"Hold-Out {stemming_oov['holdout_oov_before']*100:.2f}% -> {stemming_oov['holdout_oov_after']*100:.2f}%"
        )
        print(
            f"Hold-Out Externo (N={benchmark['holdout_size']}): "
            f"Acc={benchmark['salience_metrics']['accuracy']*100:.2f}% | "
            f"F1={benchmark['salience_metrics']['f1']*100:.2f}% | "
            f"ProjAcc={benchmark['project_accuracy']*100:.2f}%"
        )
        mmr_ev = benchmark["mmr_redundancy_eval"]
        print(
            f"MMR Redundancia ({len(mmr_ev['cases'])} repos): greedy Jaccard={mmr_ev['avg_max_jaccard_without_mmr']:.4f} -> "
            f"MMR Jaccard={mmr_ev['avg_max_jaccard_with_mmr']:.4f}"
        )
        print(
            f"Errores OOS (agrupados): {len(group_misclassified)} "
            f"(FP={report['error_analysis']['false_positives']}, FN={report['error_analysis']['false_negatives']})"
        )

    return report


if __name__ == "__main__":
    run_experimental_audit(verbose=True)

