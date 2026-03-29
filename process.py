import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split


def preprocess_assist_by_school_to_json(
    csv_path: str,
    output_dir: str,
    min_seq_len: int = 20,
    test_size: float = 0.2,
    random_state: int = 42
):
    os.makedirs(output_dir, exist_ok=True)

    # 1. 读取原始数据
    df = pd.read_csv(csv_path)

    # 2. 只保留必要字段
    df = df[
        [
            "studentId",
            "MiddleSchoolId",
            "InferredGender",
            "skill",
            "problemId",
            "startTime",
            "correct",
        ]
    ].copy()

    # 3. 基础清洗
    df = df.dropna(
        subset=[
            "studentId",
            "MiddleSchoolId",
            "skill",
            "problemId",
            "startTime",
            "correct",
            "InferredGender",
        ]
    )

    df["correct"] = df["correct"].astype(int)

    # 只保留 Male/Female
    df = df[df["InferredGender"].isin(["Male", "Female"])].copy()

    # gender 编码
    gender_map = {"Male": 0, "Female": 1}
    df["group"] = df["InferredGender"].map(gender_map)

    # 4. 处理 skill
    # 如果一个单元里有多个 skill，例如 "skill1~~skill2"
    # 第一版只取第一个
    df["skill"] = df["skill"].astype(str).apply(lambda x: x.split("~~")[0].strip())

    # 5. 全局编码：skill / question
    unique_skills = sorted(df["skill"].unique())
    skill2id = {s: i for i, s in enumerate(unique_skills)}
    id2skill = {i: s for s, i in skill2id.items()}
    df["skill_id"] = df["skill"].map(skill2id)

    unique_problems = sorted(df["problemId"].unique())
    problem2id = {p: i for i, p in enumerate(unique_problems)}
    id2problem = {i: p for p, i in problem2id.items()}
    df["question_id"] = df["problemId"].map(problem2id)

    # 6. 构建真实的 question2skill 映射
    # 如果同一个 question 对应多个 skill，默认取第一次出现的映射
    q2s_df = df[["question_id", "skill_id"]].drop_duplicates(subset=["question_id"])
    question2skill = {
        str(int(row["question_id"])): int(row["skill_id"])
        for _, row in q2s_df.iterrows()
    }

    num_questions = len(problem2id)
    num_skills = len(skill2id)

    # 7. 排序
    df = df.sort_values(by=["MiddleSchoolId", "studentId", "startTime"]).reset_index(drop=True)

    # 8. 保存 meta.json
    meta = {
        "num_questions": num_questions,
        "num_skills": num_skills,
        "problem2id": {str(k): int(v) for k, v in problem2id.items()},
        "skill2id": skill2id,
        "id2problem": {str(k): str(v) for k, v in id2problem.items()},
        "id2skill": {str(k): v for k, v in id2skill.items()},
        "question2skill": question2skill,
    }

    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 9. 按学校划分
    school_ids = sorted(df["MiddleSchoolId"].unique())
    print(f"Found schools: {school_ids}")

    all_school_stats = []

    for school_id in school_ids:
        school_df = df[df["MiddleSchoolId"] == school_id].copy()

        samples = []
        grouped = school_df.groupby("studentId")

        for student_id, g in grouped:
            g = g.sort_values("startTime")

            questions = [int(x) for x in g["question_id"].tolist()]
            skills = [int(x) for x in g["skill_id"].tolist()]
            responses = [int(x) for x in g["correct"].tolist()]
            group = int(g["group"].iloc[0])

            # 过滤过短序列
            if len(questions) < min_seq_len:
                continue

            sample = {
                "questions": questions,   # 现在这里存的是真正的 question_id
                "skills": skills,         # skill_id 单独保留
                "responses": responses,
                "group": group,
                "student_id": int(student_id),
                "school_id": int(school_id),
            }
            samples.append(sample)

        if len(samples) == 0:
            print(f"School {school_id}: no valid samples after filtering.")
            continue

        train_samples, test_samples = train_test_split(
            samples,
            test_size=test_size,
            random_state=random_state
        )

        school_dir = os.path.join(output_dir, f"school_{int(school_id)}")
        os.makedirs(school_dir, exist_ok=True)

        with open(os.path.join(school_dir, "train.json"), "w", encoding="utf-8") as f:
            json.dump(train_samples, f, ensure_ascii=False, indent=2)

        with open(os.path.join(school_dir, "test.json"), "w", encoding="utf-8") as f:
            json.dump(test_samples, f, ensure_ascii=False, indent=2)

        stats = {
            "school_id": int(school_id),
            "num_students": len(set([x["student_id"] for x in samples])),
            "num_samples": len(samples),
            "train_samples": len(train_samples),
            "test_samples": len(test_samples),
        }
        all_school_stats.append(stats)
        print(stats)

    with open(os.path.join(output_dir, "school_stats.json"), "w", encoding="utf-8") as f:
        json.dump(all_school_stats, f, ensure_ascii=False, indent=2)

    print(f"Done. Processed data saved to: {output_dir}")


if __name__ == "__main__":
    preprocess_assist_by_school_to_json(
        csv_path="assist2017.csv",
        output_dir="assist2017_by_school_question_skill",
        min_seq_len=20,
        test_size=0.2,
        random_state=42
    )