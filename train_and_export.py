import json
import os

import torch
from torch.utils.data import DataLoader

from kt_core import (
    KTConfig,
    KTSequenceDataset,
    RNNModel,
    build_question2skill_tensor,
    evaluate_one_epoch,
    kt_collate_fn,
    precompute_ability_vectors,
    save_checkpoint,
    train_one_epoch,
)
from export_utils import collect_student_level_outputs, export_all_jsons, ensure_dir


def main():
    data_root = "assist2017_by_school_question_skill"
    school_id = 2
    model_version = "FairKT-v0.3.2"
    output_dir = "artifacts"

    ensure_dir(output_dir)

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

    all_samples = train_samples + test_samples

    print(f"Loaded school_{school_id} data:")
    print(f"  train samples = {len(train_samples)}")
    print(f"  test samples  = {len(test_samples)}")
    print(f"  all samples   = {len(all_samples)}")
    print(f"  num_questions = {num_questions}")
    print(f"  num_skills    = {num_skills}")

    config = KTConfig(
        num_questions=num_questions,
        num_skills=num_skills,
    )

    print("Precomputing ability vectors...")
    train_precomputed = precompute_ability_vectors(
        train_samples, question2skill.cpu(), num_skills, config.segment_len
    )
    test_precomputed = precompute_ability_vectors(
        test_samples, question2skill.cpu(), num_skills, config.segment_len
    )
    all_precomputed = precompute_ability_vectors(
        all_samples, question2skill.cpu(), num_skills, config.segment_len
    )
    print("Done.")

    train_dataset = KTSequenceDataset(train_samples, train_precomputed)
    test_dataset = KTSequenceDataset(test_samples, test_precomputed)
    all_dataset = KTSequenceDataset(all_samples, all_precomputed)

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

    all_loader = DataLoader(
        all_dataset,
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

    model.question2skill = question2skill.to(config.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_test_auc = 0.0
    patience_counter = 0
    best_state_dict = None
    train_history = []

    for epoch in range(1, config.num_epochs + 1):
        train_stats = train_one_epoch(model, train_loader, optimizer, config)
        test_stats = evaluate_one_epoch(model, test_loader, config)

        scheduler.step(test_stats["auc"])

        epoch_ind = max(0.0, 1.0 - float(test_stats["ind_loss"]))
        epoch_group = max(0.0, 1.0 - float(test_stats["group_loss"]))
        epoch_overall = (epoch_ind + epoch_group) / 2.0

        train_history.append({
            "epoch": epoch,
            "train_auc": float(train_stats["auc"]),
            "train_acc": float(train_stats["acc"]),
            "test_auc": float(test_stats["auc"]),
            "test_acc": float(test_stats["acc"]),
            "test_loss": float(test_stats["total_loss"]),
            "individual_score": float(epoch_ind),
            "group_score": float(epoch_group),
            "overall_score": float(epoch_overall),
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train total={train_stats['total_loss']:.4f}, "
            f"pred={train_stats['pred_loss']:.4f}, "
            f"auc={train_stats['auc']:.4f}, "
            f"acc={train_stats['acc']:.4f} || "
            f"Test total={test_stats['total_loss']:.4f}, "
            f"pred={test_stats['pred_loss']:.4f}, "
            f"ind={test_stats['ind_loss']:.4f}, "
            f"group={test_stats['group_loss']:.4f}, "
            f"auc={test_stats['auc']:.4f}, "
            f"acc={test_stats['acc']:.4f}"
        )

        if test_stats["auc"] > best_test_auc:
            best_test_auc = test_stats["auc"]
            patience_counter = 0
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  => Test AUC improved to {best_test_auc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"  => Early stopping at epoch {epoch}")
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    final_test_stats = evaluate_one_epoch(model, test_loader, config)

    checkpoint_path = os.path.join(output_dir, "fairkt_checkpoint.pt")
    save_checkpoint(
        model=model,
        config=config,
        question2skill=question2skill,
        meta={
            "model_version": model_version,
            "school_id": school_id,
            "data_root": data_root,
            "raw_meta": meta,
        },
        output_path=checkpoint_path,
    )
    print(f"Saved checkpoint to: {checkpoint_path}")

    history_path = os.path.join(output_dir, "train_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(train_history, f, ensure_ascii=False, indent=2)
    print(f"Saved training history to: {history_path}")

    # 关键改动：这里导出的是全体学生
    student_records = collect_student_level_outputs(model, all_loader, config)

    export_all_jsons(
        output_dir=output_dir,
        model_version=model_version,
        train_history=train_history,
        eval_stats=final_test_stats,
        student_records=student_records,
    )
    print(f"Exported overview/students/clusters/groups/cases json to: {output_dir}")


if __name__ == "__main__":
    main()