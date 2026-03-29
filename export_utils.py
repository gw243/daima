import json
import os
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from kt_core import (
    KTConfig,
    ability_similarity_matrix,
    compute_auc_acc,
)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_rate(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_binary_stats(y_true: List[int], y_prob: List[float], threshold: float = 0.5):
    if len(y_true) == 0:
        return {"auc": 0.0, "acc": 0.0, "tpr": 0.0, "fpr": 0.0}

    y_true_np = np.array(y_true).astype(int)
    y_prob_np = np.array(y_prob).astype(float)
    y_pred_np = (y_prob_np >= threshold).astype(int)

    tp = int(((y_pred_np == 1) & (y_true_np == 1)).sum())
    tn = int(((y_pred_np == 0) & (y_true_np == 0)).sum())
    fp = int(((y_pred_np == 1) & (y_true_np == 0)).sum())
    fn = int(((y_pred_np == 0) & (y_true_np == 1)).sum())

    auc, acc = compute_auc_acc(y_true_np.tolist(), y_prob_np.tolist())
    tpr = safe_rate(tp, tp + fn)
    fpr = safe_rate(fp, fp + tn)

    return {
        "auc": float(auc),
        "acc": float(acc),
        "tpr": float(tpr),
        "fpr": float(fpr),
    }


def build_group_name(group_id: int) -> str:
    """
    你这里默认：
    0 -> female
    1 -> male
    如果你自己的数据不是这样，改这里就行
    """
    mapping = {
        0: "female",
        1: "male",
    }
    return mapping.get(int(group_id), f"group_{group_id}")


def risk_from_score(score: float, high_thr: float = 0.4, med_thr: float = 0.7) -> str:
    if score < high_thr:
        return "high"
    if score < med_thr:
        return "medium"
    return "low"


def cluster_name_from_stats(avg_mastery: float, weak_skill_count: int) -> str:
    if avg_mastery >= 0.75:
        return "高掌握稳定型"
    if avg_mastery >= 0.55:
        return "中等稳定型"
    if weak_skill_count >= 3:
        return "基础薄弱波动型"
    return "偏弱发展型"


def build_skill_name(skill_id: int) -> str:
    return f"skill_{skill_id}"


@torch.no_grad()
def collect_student_level_outputs(model, dataloader, config: KTConfig):
    """
    收集全体学生级结果，不只是测试集：
    - 每个学生整体 mastery / prediction
    - 每个 skill 的 mastery
    - ability_final
    - y_true / y_prob
    - gender(group)
    """
    model.eval()

    student_records = []

    for batch in dataloader:
        questions = batch["questions"].to(config.device)
        responses = batch["responses"].to(config.device)
        skills = batch["skills"].to(config.device)
        mask = batch["mask"].to(config.device)

        groups = batch["groups"].cpu().tolist()
        sample_indices = batch["sample_indices"].cpu().tolist()
        abilities_list = batch["abilities"]

        probs, hidden_states = model(questions, responses)

        B, T, Q = probs.shape
        if T < 2:
            continue

        next_questions = questions[:, 1:]
        next_responses = responses[:, 1:].float()
        next_skills = skills[:, 1:]
        valid_mask = mask[:, 1:] & mask[:, :-1]

        pred_prob = probs[:, :-1, :].gather(
            dim=2,
            index=next_questions.unsqueeze(-1)
        ).squeeze(-1)

        final_hidden = hidden_states[:, -1, :].detach().cpu()

        for i in range(B):
            valid_i = valid_mask[i].detach().cpu().numpy().astype(bool)
            y_true_i = next_responses[i].detach().cpu().numpy()[valid_i].tolist()
            y_prob_i = pred_prob[i].detach().cpu().numpy()[valid_i].tolist()
            skill_seq_i = next_skills[i].detach().cpu().numpy()[valid_i].tolist()

            if len(y_prob_i) == 0:
                avg_pred = 0.0
                last_pred = 0.0
            else:
                avg_pred = float(np.mean(y_prob_i))
                last_pred = float(y_prob_i[-1])

            if abilities_list[i].shape[0] > 0:
                ability_final = abilities_list[i][-1].detach().cpu()
            else:
                ability_final = torch.zeros(config.num_skills)

            # 按 skill 聚合 mastery
            skill_buckets = {}
            for s, p, t in zip(skill_seq_i, y_prob_i, y_true_i):
                s = int(s)
                if s not in skill_buckets:
                    skill_buckets[s] = {"probs": [], "truth": []}
                skill_buckets[s]["probs"].append(float(p))
                skill_buckets[s]["truth"].append(int(t))

            skills_mastery = []
            weak_skill_names = []

            for s in sorted(skill_buckets.keys()):
                mastery = float(np.mean(skill_buckets[s]["probs"])) if skill_buckets[s]["probs"] else 0.0
                skills_mastery.append({
                    "skill_id": int(s),
                    "skill_name": build_skill_name(int(s)),
                    "mastery": round(mastery, 4),
                })

            sorted_skills = sorted(skills_mastery, key=lambda x: x["mastery"])
            weak_skill_names = [x["skill_name"] for x in sorted_skills[:3]]

            student_records.append({
                "sample_idx": int(sample_indices[i]),
                "student_id": f"S{int(sample_indices[i]):04d}",
                "group": int(groups[i]),
                "group_name": build_group_name(int(groups[i])),
                "y_true": y_true_i,
                "y_prob": y_prob_i,
                "avg_prediction": avg_pred,
                "last_prediction": last_pred,
                "overall_mastery": avg_pred,
                "skills": skills_mastery,
                "weak_skills": weak_skill_names,
                "ability_final": ability_final,
                "representation_final": final_hidden[i],
            })

    return student_records


def compute_individual_scores(student_records: List[Dict], sim_sigma: float = 1.0):
    if len(student_records) == 0:
        return student_records

    abilities = torch.stack([r["ability_final"] for r in student_records], dim=0).float()
    similarities = ability_similarity_matrix(abilities, sigma=sim_sigma).cpu().numpy()
    avg_preds = np.array([r["avg_prediction"] for r in student_records], dtype=float)

    for i, r in enumerate(student_records):
        sim_i = similarities[i]
        if sim_i.sum() <= 1e-8:
            deviation = 0.0
        else:
            neighbor_avg = float((sim_i * avg_preds).sum() / (sim_i.sum() + 1e-8))
            deviation = abs(r["avg_prediction"] - neighbor_avg)

        fairness_score = float(np.clip(1.0 - deviation * 2.5, 0.0, 1.0))
        risk = risk_from_score(fairness_score)

        if risk == "high":
            explanation = "与相似学习者相比预测偏差较大"
        elif risk == "medium":
            explanation = "与相似学习者存在一定预测偏差"
        else:
            explanation = "预测与相似学习者基本一致"

        r["individual_fairness"] = round(fairness_score, 4)
        r["individual_deviation"] = round(float(deviation), 4)
        r["risk_level"] = risk
        r["explanation"] = explanation

    return student_records


def assign_clusters(student_records: List[Dict], n_clusters: int = 4):
    """
    这里先用 rule-based 的轻量分群，避免你再引入 sklearn KMeans 依赖和重写流程。
    你后面真想换 KMeans，也只改这个函数。
    """
    if len(student_records) == 0:
        return student_records

    for r in student_records:
        mastery = float(r["overall_mastery"])
        fairness = float(r["individual_fairness"])
        weak_cnt = len(r.get("weak_skills", []))

        if mastery >= 0.75 and fairness >= 0.7:
            cid = 0
        elif mastery >= 0.55:
            cid = 1
        elif fairness < 0.55:
            cid = 2
        else:
            cid = 3

        r["cluster_id"] = f"C{cid}"
        r["cluster_name"] = cluster_name_from_stats(mastery, weak_cnt)

    return student_records


def build_students_json(student_records: List[Dict]):
    items = []
    for r in student_records:
        items.append({
            "student_id": r["student_id"],
            "gender": r["group_name"],
            "cluster_id": r["cluster_id"],
            "cluster_name": r["cluster_name"],
            "overall_mastery": round(float(r["overall_mastery"]), 4),
            "avg_prediction": round(float(r["avg_prediction"]), 4),
            "last_prediction": round(float(r["last_prediction"]), 4),
            "individual_fairness": round(float(r["individual_fairness"]), 4),
            "individual_deviation": round(float(r["individual_deviation"]), 4),
            "risk_level": r["risk_level"],
            "skills": r["skills"],
            "weak_skills": r["weak_skills"],
            "explanation": r["explanation"],
        })

    return {
        "total": len(items),
        "items": items,
    }


def build_clusters_json(student_records: List[Dict]):
    buckets = {}
    for r in student_records:
        cid = r["cluster_id"]
        if cid not in buckets:
            buckets[cid] = {
                "cluster_name": r["cluster_name"],
                "students": [],
            }
        buckets[cid]["students"].append(r)

    items = []
    for cid, obj in sorted(buckets.items(), key=lambda x: x[0]):
        rows = obj["students"]
        size = len(rows)

        male_cnt = sum(1 for x in rows if x["group_name"] == "male")
        female_cnt = sum(1 for x in rows if x["group_name"] == "female")

        avg_mastery = float(np.mean([x["overall_mastery"] for x in rows])) if rows else 0.0
        avg_fairness = float(np.mean([x["individual_fairness"] for x in rows])) if rows else 0.0

        skill_scores = {}
        for x in rows:
            for s in x["skills"]:
                key = s["skill_name"]
                skill_scores.setdefault(key, []).append(float(s["mastery"]))

        skill_avg = [
            {"skill_name": k, "avg_mastery": round(float(np.mean(v)), 4)}
            for k, v in skill_scores.items()
        ]
        skill_avg_sorted = sorted(skill_avg, key=lambda x: x["avg_mastery"])
        top_weak_skills = [x["skill_name"] for x in skill_avg_sorted[:3]]
        top_strong_skills = [x["skill_name"] for x in sorted(skill_avg, key=lambda x: -x["avg_mastery"])[:3]]

        items.append({
            "cluster_id": cid,
            "cluster_name": obj["cluster_name"],
            "size": size,
            "gender_distribution": {
                "male": round(male_cnt / size, 4) if size else 0.0,
                "female": round(female_cnt / size, 4) if size else 0.0,
            },
            "avg_mastery": round(avg_mastery, 4),
            "avg_individual_fairness": round(avg_fairness, 4),
            "top_weak_skills": top_weak_skills,
            "top_strong_skills": top_strong_skills,
            "risk_level": risk_from_score(avg_fairness, high_thr=0.45, med_thr=0.7),
        })

    return {
        "total": len(items),
        "items": items,
    }


def build_groups_json(student_records: List[Dict]):
    groups = {}
    for r in student_records:
        g = r["group_name"]
        groups.setdefault(g, {
            "y_true": [],
            "y_prob": [],
            "mastery": [],
            "ind_scores": [],
            "size": 0,
        })
        groups[g]["y_true"].extend(r["y_true"])
        groups[g]["y_prob"].extend(r["y_prob"])
        groups[g]["mastery"].append(r["overall_mastery"])
        groups[g]["ind_scores"].append(r["individual_fairness"])
        groups[g]["size"] += 1

    all_tpr = []
    stats_cache = {}
    for g, obj in groups.items():
        stats = compute_binary_stats(obj["y_true"], obj["y_prob"])
        stats_cache[g] = stats
        all_tpr.append(stats["tpr"])

    mean_tpr = float(np.mean(all_tpr)) if all_tpr else 0.0

    items = []
    for g, obj in sorted(groups.items(), key=lambda x: x[0]):
        stats = stats_cache[g]
        avg_mastery = float(np.mean(obj["mastery"])) if obj["mastery"] else 0.0
        avg_individual_fairness = float(np.mean(obj["ind_scores"])) if obj["ind_scores"] else 0.0
        parity_gap = abs(stats["tpr"] - mean_tpr)
        group_fairness = avg_individual_fairness

        if group_fairness < 0.45 or parity_gap > 0.15:
            risk = "high"
        elif group_fairness < 0.65 or parity_gap > 0.08:
            risk = "medium"
        else:
            risk = "low"

        items.append({
            "group_id": g,
            "group_name": g,
            "size": obj["size"],
            "avg_mastery": round(avg_mastery, 4),
            "avg_prediction": round(float(np.mean(obj["y_prob"])) if obj["y_prob"] else 0.0, 4),
            "avg_individual_fairness": round(avg_individual_fairness, 4),
            "auc": round(stats["auc"], 4),
            "acc": round(stats["acc"], 4),
            "tpr": round(stats["tpr"], 4),
            "fpr": round(stats["fpr"], 4),
            "parity_gap": round(float(parity_gap), 4),
            "group_fairness": round(group_fairness, 4),
            "risk_level": risk,
        })

    return {
        "total": len(items),
        "items": items,
    }


def build_cases_json(student_records: List[Dict], clusters_json: Dict, groups_json: Dict, max_cases: int = 30):
    cases = []

    risky_students = sorted(
        [r for r in student_records if r["risk_level"] in ("high", "medium")],
        key=lambda x: x["individual_fairness"]
    )
    for idx, r in enumerate(risky_students[:10], start=1):
        cases.append({
            "case_id": f"C-I-{idx:03d}",
            "type": "individual",
            "target_id": r["student_id"],
            "target_name": r["student_id"],
            "reason": r["explanation"],
            "severity": r["risk_level"],
            "status": "pending" if r["risk_level"] == "high" else "processing",
        })

    risky_clusters = [x for x in clusters_json["items"] if x["risk_level"] in ("high", "medium")]
    for idx, c in enumerate(risky_clusters[:10], start=1):
        cases.append({
            "case_id": f"C-C-{idx:03d}",
            "type": "cluster",
            "target_id": c["cluster_id"],
            "target_name": c["cluster_name"],
            "reason": "该类型学生平均个体公平性偏低",
            "severity": c["risk_level"],
            "status": "pending" if c["risk_level"] == "high" else "processing",
        })

    risky_groups = [x for x in groups_json["items"] if x["risk_level"] in ("high", "medium")]
    for idx, g in enumerate(risky_groups[:10], start=1):
        reason = "组间TPR差异过大" if g["parity_gap"] > 0.08 else "群体公平性偏低"
        cases.append({
            "case_id": f"C-G-{idx:03d}",
            "type": "group",
            "target_id": g["group_id"],
            "target_name": g["group_name"],
            "reason": reason,
            "severity": g["risk_level"],
            "status": "pending" if g["risk_level"] == "high" else "processing",
        })

    return {
        "total": len(cases[:max_cases]),
        "items": cases[:max_cases],
    }


def build_overview_json(
    model_version: str,
    train_history: List[Dict],
    eval_stats: Dict,
    student_records: List[Dict],
    clusters_json: Dict,
    groups_json: Dict,
    cases_json: Dict,
):
    individual_score = float(np.mean([r["individual_fairness"] for r in student_records])) if student_records else 0.0
    group_score = float(np.mean([g["group_fairness"] for g in groups_json["items"]])) if groups_json["items"] else 0.0
    overall = (individual_score + group_score) / 2.0

    if overall < 0.45:
        risk_level = "high"
    elif overall < 0.70:
        risk_level = "medium"
    else:
        risk_level = "low"

    trend = []
    for i, h in enumerate(train_history, start=1):
        trend.append({
            "round": f"R{i}",
            "individual": round(float(h.get("individual_score", 0.0)), 4),
            "group": round(float(h.get("group_score", 0.0)), 4),
            "overall": round(float(h.get("overall_score", 0.0)), 4),
        })

    return {
        "model_version": model_version,
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "student_count": len(student_records),
        "cluster_count": clusters_json["total"],
        "group_count": groups_json["total"],
        "performance": {
            "auc": round(float(eval_stats.get("auc", 0.0)), 4),
            "acc": round(float(eval_stats.get("acc", 0.0)), 4),
            "loss": round(float(eval_stats.get("total_loss", 0.0)), 4),
        },
        "fairness": {
            "individual": round(individual_score, 4),
            "group": round(group_score, 4),
            "overall": round(overall, 4),
            "risk_level": risk_level,
        },
        "risk_summary": {
            "flagged_students": int(sum(r["risk_level"] == "high" for r in student_records)),
            "flagged_clusters": int(sum(x["risk_level"] == "high" for x in clusters_json["items"])),
            "flagged_groups": int(sum(x["risk_level"] == "high" for x in groups_json["items"])),
            "pending_cases": int(sum(x["status"] == "pending" for x in cases_json["items"])),
        },
        "trend": trend,
    }


def export_all_jsons(
    output_dir: str,
    model_version: str,
    train_history: List[Dict],
    eval_stats: Dict,
    student_records: List[Dict],
):
    ensure_dir(output_dir)

    student_records = compute_individual_scores(student_records)
    student_records = assign_clusters(student_records)

    students_json = build_students_json(student_records)
    clusters_json = build_clusters_json(student_records)
    groups_json = build_groups_json(student_records)
    cases_json = build_cases_json(student_records, clusters_json, groups_json)
    overview_json = build_overview_json(
        model_version=model_version,
        train_history=train_history,
        eval_stats=eval_stats,
        student_records=student_records,
        clusters_json=clusters_json,
        groups_json=groups_json,
        cases_json=cases_json,
    )

    save_json(overview_json, os.path.join(output_dir, "overview.json"))
    save_json(students_json, os.path.join(output_dir, "students.json"))
    save_json(clusters_json, os.path.join(output_dir, "clusters.json"))
    save_json(groups_json, os.path.join(output_dir, "groups.json"))
    save_json(cases_json, os.path.join(output_dir, "cases.json"))

    return {
        "overview": overview_json,
        "students": students_json,
        "clusters": clusters_json,
        "groups": groups_json,
        "cases": cases_json,
    }