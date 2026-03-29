import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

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
    patience: int = 5     # 早停patience

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# 2. 数据集 + 预计算能力向量
# =========================================================
def precompute_ability_vectors(
    samples: List[Dict],
    question2skill: torch.Tensor,
    num_skills: int,
    segment_len: int,
) -> Dict:
    """预计算所有样本的所有segment的能力向量和相似度矩阵"""
    precomputed = {}
    
    for sample_idx, sample in enumerate(samples):
        questions = torch.tensor(sample["questions"], dtype=torch.long)
        responses = torch.tensor(sample["responses"], dtype=torch.long).float()
        
        # 计算该样本所有boundary处的能力向量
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
        
        # 存储为张量 [num_boundaries, num_skills]
        if ability_vectors:
            precomputed[sample_idx] = torch.stack(ability_vectors, dim=0)
        else:
            precomputed[sample_idx] = torch.zeros((0, num_skills), dtype=torch.float32)
    
    return precomputed


class KTSequenceDataset(Dataset):
    def __init__(self, samples: List[Dict], precomputed_abilities: Dict = None):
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
        }
        if "skills" in item:
            out["skills"] = torch.tensor(item["skills"], dtype=torch.long)
        
        # 返回预计算的能力向量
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
    
    # 收集预计算的能力向量
    abilities_list = []

    for i, item in enumerate(batch):
        L = len(item["questions"])
        questions[i, :L] = item["questions"]
        responses[i, :L] = item["responses"]
        if "skills" in item:
            skills[i, :L] = item["skills"]
        mask[i, :L] = True
        groups[i] = item["group"]
        
        if "abilities" in item:
            abilities_list.append(item["abilities"])

    result = {
        "questions": questions,
        "responses": responses,
        "skills": skills,
        "mask": mask,
        "groups": groups,
    }
    
    # 能力向量存储为列表（每个样本的段数可能不同）
    if abilities_list:
        result["abilities"] = abilities_list
    
    return result


# =========================================================
# 3. Embedding版 RNNModel
# ---------------------------------------------------------
# interaction_id = question + response * num_questions
# 一共 2 * num_questions 个 interaction
# =========================================================
class RNNModel(nn.Module):
    def __init__(self, num_questions, embed_dim, hidden_dim, layer_dim, output_dim, device):
        super(RNNModel, self).__init__()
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
            nonlinearity='tanh'
        )
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sig = nn.Sigmoid()

    def build_interaction_ids(self, questions: torch.Tensor, responses: torch.Tensor) -> torch.Tensor:
        """
        正确: [0, Q-1]
        错误: [Q, 2Q-1]
        """
        return questions + responses * self.num_questions

    def forward(self, questions: torch.Tensor, responses: torch.Tensor):
        """
        questions: [B, T]
        responses: [B, T]
        returns:
            probs: [B, T, Q]
            hidden_states: [B, T, H]
        """
        interaction_ids = self.build_interaction_ids(questions, responses)   # [B, T]
        x = self.embedding(interaction_ids)                                  # [B, T, E]

        h0 = torch.zeros(self.layer_dim, questions.size(0), self.hidden_dim, device=self.device)
        out, hn = self.rnn(x, h0)                                            # [B, T, H]

        probs = self.sig(self.fc(out))                                       # [B, T, Q]
        return probs, out


# =========================================================
# 4. 预测loss / metrics
# =========================================================
def compute_prediction_loss(
    probs: torch.Tensor,        # [B, T, Q]
    questions: torch.Tensor,    # [B, T]
    responses: torch.Tensor,    # [B, T]
    mask: torch.Tensor,         # [B, T]
) -> torch.Tensor:
    """
    用 t 时刻预测 t+1 时刻 question 的正确率
    """
    B, T, Q = probs.shape
    device = probs.device

    if T < 2:
        return torch.tensor(0.0, device=device)

    next_questions = questions[:, 1:]           # [B, T-1]
    next_responses = responses[:, 1:].float()   # [B, T-1]
    valid_mask = mask[:, 1:] & mask[:, :-1]

    pred_prob = probs[:, :-1, :].gather(
        dim=2,
        index=next_questions.unsqueeze(-1)
    ).squeeze(-1)   # [B, T-1]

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


# =========================================================
# 5. 动态 ability vector + 相似度
# =========================================================
def segment_boundaries(seq_len: int, segment_len: int) -> List[int]:
    boundaries = []
    end_idx = segment_len - 1
    while end_idx < seq_len:
        boundaries.append(end_idx)
        end_idx += segment_len
    return boundaries


def build_dynamic_ability_vector(
    questions: torch.Tensor,
    responses: torch.Tensor,
    question2skill: torch.Tensor,
    num_skills: int,
    end_idx: int,
) -> torch.Tensor:
    """
    用 question -> skill，把历史序列转成 skill-level ability vector
    R_k = (correct_k - wrong_k) / attempts_k
    """
    device = questions.device
    skills = question2skill[questions[: end_idx + 1]]
    ans = responses[: end_idx + 1].float()

    correct_cnt = torch.zeros(num_skills, device=device)
    wrong_cnt = torch.zeros(num_skills, device=device)

    correct_cnt.scatter_add_(0, skills, ans)
    wrong_cnt.scatter_add_(0, skills, 1.0 - ans)

    attempts = correct_cnt + wrong_cnt
    ability = torch.zeros(num_skills, device=device)

    valid = attempts > 0
    ability[valid] = (correct_cnt[valid] - wrong_cnt[valid]) / attempts[valid]
    return ability


def batch_dynamic_ability_vectors(
    questions: torch.Tensor,
    responses: torch.Tensor,
    mask: torch.Tensor,
    question2skill: torch.Tensor,
    num_skills: int,
    boundary_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = questions.shape
    device = questions.device

    valid_indices = []
    ability_list = []

    for i in range(B):
        valid_len = int(mask[i].sum().item())
        if valid_len > boundary_idx:
            ability = build_dynamic_ability_vector(
                questions=questions[i],
                responses=responses[i],
                question2skill=question2skill,
                num_skills=num_skills,
                end_idx=boundary_idx,
            )
            valid_indices.append(i)
            ability_list.append(ability)

    if len(ability_list) == 0:
        return (
            torch.empty(0, num_skills, device=device),
            torch.empty(0, dtype=torch.long, device=device)
        )

    return torch.stack(ability_list, dim=0), torch.tensor(valid_indices, device=device)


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


# =========================================================
# 6. 公平性损失
# =========================================================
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
    hidden_states: torch.Tensor,     # [B, T, H]
    abilities_list: List[torch.Tensor],  # 预计算的能力向量
    groups: torch.Tensor,
    boundaries: List[int],
    config: KTConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """使用预计算的能力向量计算公平性损失"""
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
        # 收集该boundary处有效样本的能力向量
        valid_indices = []
        ability_vectors_list = []
        
        for batch_idx, abilities in enumerate(abilities_list):
            # abilities shape: [num_boundaries, num_skills]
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

        ind_loss_z = individual_fairness_loss(
            representations=h_z,
            similarity_matrix=S_z,
            eps=config.eps,
        )

        group_loss_z = group_fairness_loss(
            representations=h_z,
            similarity_matrix=S_z,
            groups=g_z,
            eps=config.eps,
        )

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
# 7. 训练与验证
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
        "lambda_ind": 0.0,  # 记录实际使用的ind fairness权重
        "lambda_group": 0.0,  # 记录实际使用的group fairness权重
    }
    steps = 0

    all_y_true = []
    all_y_prob = []

    shrink_ind = False
    shrink_group = False

    for batch in dataloader:
        optimizer.zero_grad()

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

        if "abilities" in batch:
            ind_loss, group_loss = dynamic_fairness_losses_precomputed(
                hidden_states=hidden_states,
                abilities_list=batch["abilities"],
                groups=groups,
                boundaries=segment_boundaries(hidden_states.size(1), config.segment_len),
                config=config,
            )
            
            ind_loss_val = float(ind_loss.detach().cpu())
            group_loss_val = float(group_loss.detach().cpu())

            # 一旦触发，后续step都使用低权重（保持状态）
            if ind_loss_val < 3:
                shrink_ind = True
            if group_loss_val < 3:
                shrink_group = True

            if shrink_ind:
                lambda_ind = config.lambda_ind * 0.00001
            else:
                lambda_ind = config.lambda_ind

            if shrink_group:
                lambda_group = config.lambda_group * 0.00001
            else:
                lambda_group = config.lambda_group
        else:
            ind_loss = torch.tensor(0.0, device=config.device)
            group_loss = torch.tensor(0.0, device=config.device)
            lambda_ind = config.lambda_ind
            lambda_group = config.lambda_group

        total_loss = (
            pred_loss
            + lambda_ind * ind_loss
            + lambda_group * group_loss
        )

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

        y_true, y_prob = collect_predictions(
            probs=probs,
            questions=questions,
            responses=responses,
            mask=mask,
        )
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
        if ind_loss_val < 1:
            lambda_ind = config.lambda_ind * 0.1
        else:
            lambda_ind = config.lambda_ind

        group_loss_val = float(group_loss.detach().cpu())
        if group_loss_val < 0.01:
            lambda_group = config.lambda_group * 0.1
        else:
            lambda_group = config.lambda_group

        total_loss = (
            pred_loss
            + lambda_ind * ind_loss
            + lambda_group * group_loss
        )

        running["total_loss"] += float(total_loss.detach().cpu())
        running["pred_loss"] += float(pred_loss.detach().cpu())
        running["ind_loss"] += float(ind_loss.detach().cpu())
        running["group_loss"] += float(group_loss.detach().cpu())
        running["lambda_ind"] += lambda_ind
        running["lambda_group"] += lambda_group
        steps += 1

        y_true, y_prob = collect_predictions(
            probs=probs,
            questions=questions,
            responses=responses,
            mask=mask,
        )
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


# =========================================================
# 8. 工具函数
# =========================================================
def build_question2skill_tensor(
    question2skill_dict: Dict[int, int],
    num_questions: int,
) -> torch.Tensor:
    q2s = torch.zeros(num_questions, dtype=torch.long)
    for q, s in question2skill_dict.items():
        q2s[q] = s
    return q2s


# =========================================================
# 9. 主程序
# =========================================================
def example_main():
    data_root = "assist2017_by_school_question_skill"
    school_id = 2

    meta_path = f"{data_root}/meta.json"
    train_path = f"{data_root}/school_{school_id}/train.json"
    test_path = f"{data_root}/school_{school_id}/test.json"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    num_questions = int(meta["num_questions"])
    num_skills = int(meta["num_skills"])
    question2skill_dict = {int(k): int(v) for k, v in meta["question2skill"].items()}

    question2skill = build_question2skill_tensor(
        question2skill_dict,
        num_questions=num_questions
    )

    with open(train_path, "r", encoding="utf-8") as f:
        train_samples = json.load(f)

    with open(test_path, "r", encoding="utf-8") as f:
        test_samples = json.load(f)

    print(f"Loaded school_{school_id} data:")
    print(f"  train samples = {len(train_samples)}")
    print(f"  test samples  = {len(test_samples)}")
    print(f"  num_questions = {num_questions}")
    print(f"  num_skills    = {num_skills}")

    if len(train_samples) > 0:
        print("First sample keys:", train_samples[0].keys())
        print("First sample len:", len(train_samples[0]["questions"]), len(train_samples[0]["responses"]))
        print("First sample group:", train_samples[0]["group"])

    config = KTConfig(
        num_questions=num_questions,
        num_skills=num_skills,
        # 使用新的默认配置，不再手动覆盖
    )

    print(f"Precomputing ability vectors...")
    train_precomputed = precompute_ability_vectors(
        train_samples, question2skill.cpu(), num_skills, config.segment_len
    )
    test_precomputed = precompute_ability_vectors(
        test_samples, question2skill.cpu(), num_skills, config.segment_len
    )
    print(f"  Done!")

    train_dataset = KTSequenceDataset(train_samples, train_precomputed)
    test_dataset = KTSequenceDataset(test_samples, test_precomputed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=kt_collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=kt_collate_fn,
    )

    model = RNNModel(
        num_questions=config.num_questions,
        embed_dim=config.embed_dim,
        hidden_dim=config.hidden_dim,
        layer_dim=config.layer_dim,
        output_dim=config.num_questions,
        device=config.device,
    ).to(config.device)

    # 挂在模型上，方便 fairness 部分调用
    model.question2skill = question2skill.to(config.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    best_test_auc = 0.0
    patience_counter = 0

    for epoch in range(1, config.num_epochs + 1):
        train_stats = train_one_epoch(model, train_loader, optimizer, config)
        test_stats = evaluate_one_epoch(model, test_loader, config)
        
        # 学习率调度
        scheduler.step(test_stats['auc'])

        print(
            f"Epoch {epoch:02d} | "
            f"Train total={train_stats['total_loss']:.4f}, "
            f"pred={train_stats['pred_loss']:.4f}, "
            f"ind={train_stats['ind_loss']:.4f}, "
            f"group={train_stats['group_loss']:.4f}, "
            f"lambda_ind={train_stats['lambda_ind']:.2e}, "
            f"lambda_group={train_stats['lambda_group']:.2e}, "
            f"auc={train_stats['auc']:.4f}, "
            f"acc={train_stats['acc']:.4f} || "
            f"Test total={test_stats['total_loss']:.4f}, "
            f"pred={test_stats['pred_loss']:.4f}, "
            f"ind={test_stats['ind_loss']:.4f}, "
            f"group={test_stats['group_loss']:.4f}, "
            f"auc={test_stats['auc']:.4f}, "
            f"acc={test_stats['acc']:.4f}"
        )
        
        # 早停机制
        if test_stats['auc'] > best_test_auc:
            best_test_auc = test_stats['auc']
            patience_counter = 0
            print(f"  => Test AUC improved to {best_test_auc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"  => Early stopping at epoch {epoch}")
                break


if __name__ == "__main__":
    example_main()