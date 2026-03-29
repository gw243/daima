import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =========================================================
# 1. 配置
# =========================================================
@dataclass
class KTConfig:
    num_questions: int
    num_skills: int

    embed_dim: int = 64
    hidden_dim: int = 128
    layer_dim: int = 1
    dropout: float = 0.0

    segment_len: int = 50
    lambda_ind: float = 1e-2
    lambda_group: float = 1e-3
    sim_sigma: float = 1.0
    eps: float = 1e-4

    batch_size: int = 32
    lr: float = 1e-3
    num_epochs: int = 20
    patience: int = 5

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# 2. 数据集 + 预计算能力向量
# =========================================================
def segment_boundaries(seq_len: int, segment_len: int) -> List[int]:
    boundaries = []
    end_idx = segment_len - 1
    while end_idx < seq_len:
        boundaries.append(end_idx)
        end_idx += segment_len
    return boundaries


def precompute_ability_vectors(
    samples: List[Dict],
    question2skill: torch.Tensor,
    num_skills: int,
    segment_len: int,
) -> Dict[int, torch.Tensor]:
    precomputed = {}

    for sample_idx, sample in enumerate(samples):
        questions = torch.tensor(sample["questions"], dtype=torch.long)
        responses = torch.tensor(sample["responses"], dtype=torch.long).float()

        boundaries = segment_boundaries(len(questions), segment_len)
        ability_vectors = []

        for b_idx in boundaries:
            skills = question2skill[questions[: b_idx + 1]]
            ans = responses[: b_idx + 1]

            correct_cnt = torch.zeros(num_skills, dtype=torch.float32)
            wrong_cnt = torch.zeros(num_skills, dtype=torch.float32)

            correct_cnt.scatter_add_(0, skills, ans)
            wrong_cnt.scatter_add_(0, skills, 1.0 - ans)

            attempts = correct_cnt + wrong_cnt
            ability = torch.zeros(num_skills, dtype=torch.float32)
            valid = attempts > 0
            ability[valid] = (correct_cnt[valid] - wrong_cnt[valid]) / attempts[valid]

            ability_vectors.append(ability)

        if ability_vectors:
            precomputed[sample_idx] = torch.stack(ability_vectors, dim=0)
        else:
            precomputed[sample_idx] = torch.zeros((0, num_skills), dtype=torch.float32)

    return precomputed


class KTSequenceDataset(Dataset):
    def __init__(self, samples: List[Dict], precomputed_abilities: Optional[Dict[int, torch.Tensor]] = None):
        self.samples = samples
        self.precomputed_abilities = precomputed_abilities or {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        out = {
            "questions": torch.tensor(item["questions"], dtype=torch.long),
            "responses": torch.tensor(item["responses"], dtype=torch.long),
            "group": torch.tensor(item["group"], dtype=torch.long),
            "sample_idx": idx,
        }
        if "skills" in item:
            out["skills"] = torch.tensor(item["skills"], dtype=torch.long)

        if idx in self.precomputed_abilities:
            out["abilities"] = self.precomputed_abilities[idx]

        return out


def kt_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    batch_size = len(batch)
    max_len = max(len(x["questions"]) for x in batch)

    questions = torch.zeros(batch_size, max_len, dtype=torch.long)
    responses = torch.zeros(batch_size, max_len, dtype=torch.long)
    skills = torch.zeros(batch_size, max_len, dtype=torch.long)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    groups = torch.zeros(batch_size, dtype=torch.long)
    sample_indices = torch.zeros(batch_size, dtype=torch.long)

    abilities_list = []

    for i, item in enumerate(batch):
        L = len(item["questions"])
        questions[i, :L] = item["questions"]
        responses[i, :L] = item["responses"]
        if "skills" in item:
            skills[i, :L] = item["skills"]
        mask[i, :L] = True
        groups[i] = item["group"]
        sample_indices[i] = item["sample_idx"]

        if "abilities" in item:
            abilities_list.append(item["abilities"])
        else:
            abilities_list.append(torch.zeros((0, 1), dtype=torch.float32))

    result = {
        "questions": questions,
        "responses": responses,
        "skills": skills,
        "mask": mask,
        "groups": groups,
        "sample_indices": sample_indices,
        "abilities": abilities_list,
    }
    return result


# =========================================================
# 3. RNNModel
# =========================================================
class RNNModel(nn.Module):
    def __init__(self, num_questions, embed_dim, hidden_dim, layer_dim, output_dim, device):
        super().__init__()
        self.num_questions = num_questions
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.output_dim = output_dim
        self.device = device

        self.num_interactions = 2 * num_questions
        self.embedding = nn.Embedding(self.num_interactions, embed_dim)

        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=layer_dim,
            batch_first=True,
            nonlinearity="tanh"
        )
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sig = nn.Sigmoid()

    def build_interaction_ids(self, questions: torch.Tensor, responses: torch.Tensor) -> torch.Tensor:
        return questions + responses * self.num_questions

    def forward(self, questions: torch.Tensor, responses: torch.Tensor):
        interaction_ids = self.build_interaction_ids(questions, responses)
        x = self.embedding(interaction_ids)

        h0 = torch.zeros(self.layer_dim, questions.size(0), self.hidden_dim, device=self.device)
        out, _ = self.rnn(x, h0)

        probs = self.sig(self.fc(out))
        return probs, out


# =========================================================
# 4. metrics / loss
# =========================================================
def compute_prediction_loss(
    probs: torch.Tensor,
    questions: torch.Tensor,
    responses: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    _, T, _ = probs.shape
    device = probs.device

    if T < 2:
        return torch.tensor(0.0, device=device)

    next_questions = questions[:, 1:]
    next_responses = responses[:, 1:].float()
    valid_mask = mask[:, 1:] & mask[:, :-1]

    pred_prob = probs[:, :-1, :].gather(
        dim=2,
        index=next_questions.unsqueeze(-1)
    ).squeeze(-1)

    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    loss = F.binary_cross_entropy(
        pred_prob[valid_mask],
        next_responses[valid_mask]
    )
    return loss


def collect_predictions(
    probs: torch.Tensor,
    questions: torch.Tensor,
    responses: torch.Tensor,
    mask: torch.Tensor,
):
    if probs.size(1) < 2:
        return np.array([]), np.array([])

    next_questions = questions[:, 1:]
    next_responses = responses[:, 1:].float()
    valid_mask = mask[:, 1:] & mask[:, :-1]

    pred_prob = probs[:, :-1, :].gather(
        dim=2,
        index=next_questions.unsqueeze(-1)
    ).squeeze(-1)

    if valid_mask.sum() == 0:
        return np.array([]), np.array([])

    y_true = next_responses[valid_mask].detach().cpu().numpy()
    y_prob = pred_prob[valid_mask].detach().cpu().numpy()
    return y_true, y_prob


def compute_auc_acc(y_true_all, y_prob_all):
    if len(y_true_all) == 0:
        return 0.0, 0.0

    y_true_all = np.array(y_true_all)
    y_prob_all = np.array(y_prob_all)

    if len(np.unique(y_true_all)) < 2:
        auc = 0.0
    else:
        auc = roc_auc_score(y_true_all, y_prob_all)

    y_pred_all = (y_prob_all >= 0.5).astype(int)
    acc = accuracy_score(y_true_all, y_pred_all)
    return float(auc), float(acc)


def pairwise_sqdist(x: torch.Tensor) -> torch.Tensor:
    x2 = (x ** 2).sum(dim=1, keepdim=True)
    dist = x2 + x2.t() - 2.0 * (x @ x.t())
    return torch.clamp(dist, min=0.0)


def ability_similarity_matrix(
    ability_vectors: torch.Tensor,
    sigma: float = 1.0,
) -> torch.Tensor:
    if ability_vectors.size(0) == 0:
        return ability_vectors.new_zeros((0, 0))

    dist2 = pairwise_sqdist(ability_vectors)
    S = torch.exp(-dist2 / (sigma ** 2 + 1e-8))
    S.fill_diagonal_(0.0)
    return S


def individual_fairness_loss(
    representations: torch.Tensor,
    similarity_matrix: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    if representations.size(0) <= 1:
        return representations.new_tensor(0.0)

    dist2 = pairwise_sqdist(representations)
    weighted = similarity_matrix * dist2
    denom = similarity_matrix.sum()
    if denom <= eps:
        return representations.new_tensor(0.0)
    return weighted.sum() / (denom + eps)


def group_internal_fairness(
    representations: torch.Tensor,
    similarity_matrix: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    return individual_fairness_loss(representations, similarity_matrix, eps)


def group_fairness_loss(
    representations: torch.Tensor,
    similarity_matrix: torch.Tensor,
    groups: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    unique_groups = torch.unique(groups)
    fairness_values = []

    for g in unique_groups:
        idx = (groups == g).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() <= 1:
            continue

        h_g = representations[idx]
        S_g = similarity_matrix[idx][:, idx]
        F_g = group_internal_fairness(h_g, S_g, eps)
        fairness_values.append(F_g)

    if len(fairness_values) <= 1:
        return representations.new_tensor(0.0)

    fairness_values = torch.stack(fairness_values)
    loss = representations.new_tensor(0.0)
    count = 0

    for i in range(len(fairness_values)):
        for j in range(i + 1, len(fairness_values)):
            loss = loss + (fairness_values[i] - fairness_values[j]) ** 2
            count += 1

    return loss / max(count, 1)


def dynamic_fairness_losses_precomputed(
    hidden_states: torch.Tensor,
    abilities_list: List[torch.Tensor],
    groups: torch.Tensor,
    boundaries: List[int],
    config: KTConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = hidden_states.device

    if len(boundaries) == 0:
        return (
            torch.tensor(0.0, device=device),
            torch.tensor(0.0, device=device)
        )

    total_ind_loss = torch.tensor(0.0, device=device)
    total_group_loss = torch.tensor(0.0, device=device)
    valid_count = 0

    for b_idx_in_boundaries, b_idx in enumerate(boundaries):
        valid_indices = []
        ability_vectors_list = []

        for batch_idx, abilities in enumerate(abilities_list):
            if b_idx_in_boundaries < abilities.shape[0]:
                valid_indices.append(batch_idx)
                ability_vectors_list.append(abilities[b_idx_in_boundaries])

        if len(ability_vectors_list) <= 1:
            continue

        ability_vectors = torch.stack(ability_vectors_list, dim=0).to(device)
        valid_indices_tensor = torch.tensor(valid_indices, device=device)

        S_z = ability_similarity_matrix(ability_vectors, sigma=config.sim_sigma)

        h_z = hidden_states[valid_indices_tensor, b_idx, :]
        g_z = groups[valid_indices_tensor]

        ind_loss_z = individual_fairness_loss(h_z, S_z, eps=config.eps)
        group_loss_z = group_fairness_loss(h_z, S_z, g_z, eps=config.eps)

        total_ind_loss += ind_loss_z
        total_group_loss += group_loss_z
        valid_count += 1

    if valid_count == 0:
        return (
            torch.tensor(0.0, device=device),
            torch.tensor(0.0, device=device)
        )

    return total_ind_loss / valid_count, total_group_loss / valid_count


# =========================================================
# 5. 训练 / 验证
# =========================================================
def train_one_epoch(
    model: RNNModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: KTConfig,
) -> Dict[str, float]:
    model.train()

    running = {
        "total_loss": 0.0,
        "pred_loss": 0.0,
        "ind_loss": 0.0,
        "group_loss": 0.0,
        "lambda_ind": 0.0,
        "lambda_group": 0.0,
    }
    steps = 0
    all_y_true = []
    all_y_prob = []

    for batch in dataloader:
        optimizer.zero_grad()

        questions = batch["questions"].to(config.device)
        responses = batch["responses"].to(config.device)
        mask = batch["mask"].to(config.device)

        probs, _ = model(questions, responses)

        pred_loss = compute_prediction_loss(
            probs=probs,
            questions=questions,
            responses=responses,
            mask=mask,
        )

        ind_loss = torch.tensor(0.0, device=config.device)
        group_loss = torch.tensor(0.0, device=config.device)
        lambda_ind = 0.0
        lambda_group = 0.0

        total_loss = pred_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        running["total_loss"] += float(total_loss.detach().cpu())
        running["pred_loss"] += float(pred_loss.detach().cpu())
        running["ind_loss"] += float(ind_loss.detach().cpu())
        running["group_loss"] += float(group_loss.detach().cpu())
        running["lambda_ind"] += lambda_ind
        running["lambda_group"] += lambda_group
        steps += 1

        y_true, y_prob = collect_predictions(probs, questions, responses, mask)
        if len(y_true) > 0:
            all_y_true.extend(y_true.tolist())
            all_y_prob.extend(y_prob.tolist())

    if steps == 0:
        running["auc"] = 0.0
        running["acc"] = 0.0
        return running

    for k in ["total_loss", "pred_loss", "ind_loss", "group_loss", "lambda_ind", "lambda_group"]:
        running[k] /= steps

    auc, acc = compute_auc_acc(all_y_true, all_y_prob)
    running["auc"] = auc
    running["acc"] = acc
    return running


@torch.no_grad()
def evaluate_one_epoch(
    model: RNNModel,
    dataloader: DataLoader,
    config: KTConfig,
) -> Dict[str, float]:
    model.eval()

    running = {
        "total_loss": 0.0,
        "pred_loss": 0.0,
        "ind_loss": 0.0,
        "group_loss": 0.0,
        "lambda_ind": 0.0,
        "lambda_group": 0.0,
    }
    steps = 0
    all_y_true = []
    all_y_prob = []

    for batch in dataloader:
        questions = batch["questions"].to(config.device)
        responses = batch["responses"].to(config.device)
        mask = batch["mask"].to(config.device)
        groups = batch["groups"].to(config.device)

        probs, hidden_states = model(questions, responses)

        pred_loss = compute_prediction_loss(
            probs=probs,
            questions=questions,
            responses=responses,
            mask=mask,
        )

        ind_loss, group_loss = dynamic_fairness_losses_precomputed(
            hidden_states=hidden_states,
            abilities_list=batch.get("abilities", []),
            groups=groups,
            boundaries=segment_boundaries(hidden_states.size(1), config.segment_len),
            config=config,
        )

        ind_loss_val = float(ind_loss.detach().cpu())
        lambda_ind = config.lambda_ind * 0.1 if ind_loss_val < 1 else config.lambda_ind

        group_loss_val = float(group_loss.detach().cpu())
        lambda_group = config.lambda_group * 0.1 if group_loss_val < 0.01 else config.lambda_group

        total_loss = pred_loss + lambda_ind * ind_loss + lambda_group * group_loss

        running["total_loss"] += float(total_loss.detach().cpu())
        running["pred_loss"] += float(pred_loss.detach().cpu())
        running["ind_loss"] += float(ind_loss.detach().cpu())
        running["group_loss"] += float(group_loss.detach().cpu())
        running["lambda_ind"] += lambda_ind
        running["lambda_group"] += lambda_group
        steps += 1

        y_true, y_prob = collect_predictions(probs, questions, responses, mask)
        if len(y_true) > 0:
            all_y_true.extend(y_true.tolist())
            all_y_prob.extend(y_prob.tolist())

    if steps == 0:
        running["auc"] = 0.0
        running["acc"] = 0.0
        running["lambda_ind"] = 0.0
        running["lambda_group"] = 0.0
        return running

    for k in ["total_loss", "pred_loss", "ind_loss", "group_loss", "lambda_ind", "lambda_group"]:
        running[k] /= steps

    auc, acc = compute_auc_acc(all_y_true, all_y_prob)
    running["auc"] = auc
    running["acc"] = acc
    return running


def build_question2skill_tensor(
    question2skill_dict: Dict[int, int],
    num_questions: int,
) -> torch.Tensor:
    q2s = torch.zeros(num_questions, dtype=torch.long)
    for q, s in question2skill_dict.items():
        q2s[q] = s
    return q2s


def save_checkpoint(
    model: RNNModel,
    config: KTConfig,
    question2skill: torch.Tensor,
    meta: Dict,
    output_path: str,
):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": asdict(config),
        "num_questions": config.num_questions,
        "num_skills": config.num_skills,
        "question2skill": question2skill.cpu(),
        "meta": meta,
    }
    torch.save(checkpoint, output_path)


def load_checkpoint(checkpoint_path: str, map_location: str = "cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)

    cfg = checkpoint["config"]
    config = KTConfig(**cfg)

    model = RNNModel(
        num_questions=config.num_questions,
        embed_dim=config.embed_dim,
        hidden_dim=config.hidden_dim,
        layer_dim=config.layer_dim,
        output_dim=config.num_questions,
        device=config.device,
    ).to(map_location)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    question2skill = checkpoint["question2skill"]
    return model, config, question2skill, checkpoint.get("meta", {})