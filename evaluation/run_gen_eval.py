"""
第8章 RAG 系统端到端生成质量评测脚本（16条分层抽样查询：Baseline vs Full Improved）
使用 DeepSeek (deepseek-chat, temperature=0.0) 作为 LLM-as-a-Judge 评分：
  - Faithfulness (忠实度 1-5)
  - Answer Relevancy (相关性 1-5)
  - Completeness (完整性 1-5，参考 ground_truth reference_points)
同时统计客观指标：non_empty_context_rate（有效非空上下文率）、avg_e2e_latency_s。
"""

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from langchain_community.chat_models import ChatOpenAI

EVAL_DIR = Path(__file__).resolve().parent
C8_DIR = EVAL_DIR.parent
DATA_DIR = C8_DIR / "data" / "cook"
CACHE_DIR = EVAL_DIR / "cache"
sys.path.insert(0, str(C8_DIR))

from config import RAGConfig
from main import RecipeRAGSystem

TARGET_QUERY_IDS = [
    "D01", "D02", "D03", "D05",  # detail (含 戚风蛋糕、牛排 长菜谱)
    "I01", "I02", "I04", "I11",  # ingredient_step
    "S01", "S03", "S05", "S10",  # semantic_recommend
    "M01", "M05", "M07", "M12",  # metadata_filter (含 半成品)
]


def is_context_non_empty(context_str: str) -> bool:
    """判断 _build_context 返回是否真正包含食谱正文"""
    stripped = context_str.replace("=", "").strip()
    return bool(stripped) and stripped != "暂无相关食谱信息。"


def parse_judge_json(text: str) -> Dict[str, Any]:
    """解析裁判模型返回的JSON评分"""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*?\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    raise ValueError(f"无法解析裁判JSON: {text[:200]}")


def run_single_query_with_capture(system: RecipeRAGSystem, question: str) -> Dict[str, Any]:
    """复现 RecipeRAGSystem.ask_question 流程并捕获中间检索上下文"""
    t0 = time.perf_counter()
    route_type = system.generation_module.query_router(question)
    if route_type == "list":
        rewritten_query = question
    else:
        rewritten_query = system.generation_module.query_rewrite(question)

    filters = system._extract_filters_from_query(question)
    # 忠实体现基线不支持 半成品 分类
    if not system.config.enable_contextual_chunking and filters.get("category") == "半成品":
        filters.pop("category", None)

    if filters:
        relevant_chunks = system.retrieval_module.metadata_filtered_search(
            rewritten_query, filters, top_k=system.config.top_k
        )
    else:
        relevant_chunks = system.retrieval_module.hybrid_search(
            rewritten_query, top_k=system.config.top_k
        )

    if not relevant_chunks:
        return {
            "route_type": route_type,
            "rewritten_query": rewritten_query,
            "retrieved_dishes": [],
            "non_empty_context": False,
            "context_chars": 0,
            "answer": "抱歉，没有找到相关的食谱信息。请尝试其他菜品名称或关键词。",
            "latency_s": time.perf_counter() - t0,
        }

    relevant_docs = system.data_module.get_parent_documents(
        relevant_chunks,
        score_aware=system.config.use_score_aware_parent_ranking,
    )
    retrieved_dishes = [d.metadata.get("dish_name", "未知") for d in relevant_docs]

    if route_type == "list":
        context_str = system.generation_module._build_context(relevant_docs)
        non_empty = len(relevant_docs) > 0
        answer = system.generation_module.generate_list_answer(question, relevant_docs)
    elif route_type == "detail":
        context_str = system.generation_module._build_context(relevant_docs)
        non_empty = is_context_non_empty(context_str)
        answer = system.generation_module.generate_step_by_step_answer(question, relevant_docs)
    else:
        context_str = system.generation_module._build_context(relevant_docs)
        non_empty = is_context_non_empty(context_str)
        answer = system.generation_module.generate_basic_answer(question, relevant_docs)

    return {
        "route_type": route_type,
        "rewritten_query": rewritten_query,
        "retrieved_dishes": retrieved_dishes,
        "non_empty_context": non_empty,
        "context_chars": len(context_str.replace("=", "").strip()),
        "context_preview": context_str[:1200],
        "answer": answer,
        "latency_s": time.perf_counter() - t0,
    }


def judge_answer(
    judge_llm: ChatOpenAI,
    item: Dict[str, Any],
    run_out: Dict[str, Any],
) -> Dict[str, Any]:
    prompt = f"""你是一位严谨的 RAG 系统评测专家。请根据用户问题、系统检索到的参考菜谱信息以及标准参考要点，对系统生成的回答进行打分（1-5分整数）。

【用户问题】
{item['query']}

【期望命中的菜品】
{', '.join(item['ground_truth_dishes'])}

【标准参考要点】
{chr(10).join('- ' + p for p in item.get('reference_points', []))}

【系统检索到的菜品】
{', '.join(run_out['retrieved_dishes']) if run_out['retrieved_dishes'] else '无'}

【系统拼接的上下文有效字符数】
{run_out['context_chars']}

【系统生成的回答】
{run_out['answer'][:2500]}

请严格按以下维度打分（1=很差，3=基本合格，5=非常优秀）：
1. faithfulness (1-5)：回答是否忠实于检索到的真实菜谱内容且未出现明显幻觉或脱离上下文的编造？若上下文为空却凭空作答或直接失败，扣分。
2. answer_relevancy (1-5)：回答是否直接、清晰地解决了用户的核心问题与筛选需求？
3. completeness (1-5)：结合【标准参考要点】与【期望命中的菜品】，关键食材、用量、步骤或推荐列表是否覆盖完整？

请仅输出一个合法的 JSON 对象，不要附加 markdown 代码块或额外解释：
{{"faithfulness": 5, "answer_relevancy": 5, "completeness": 5, "reason": "简短评语"}}"""

    last_err = None
    for _ in range(2):
        try:
            resp = judge_llm.invoke(prompt)
            parsed = parse_judge_json(resp.content)
            return {
                "faithfulness": int(parsed["faithfulness"]),
                "answer_relevancy": int(parsed["answer_relevancy"]),
                "completeness": int(parsed["completeness"]),
                "reason": str(parsed.get("reason", "")),
            }
        except Exception as e:
            last_err = e
    raise RuntimeError(f"裁判打分失败 ({item['id']}): {last_err}")


def build_system(is_baseline: bool) -> RecipeRAGSystem:
    if is_baseline:
        cfg = RAGConfig.baseline()
        cfg.index_save_path = str(CACHE_DIR / "index_raw")
    else:
        cfg = RAGConfig()
        cfg.index_save_path = str(CACHE_DIR / "index_ctx")
    cfg.data_path = str(DATA_DIR)
    sys_obj = RecipeRAGSystem(config=cfg)
    sys_obj.initialize_system()
    sys_obj.build_knowledge_base()
    return sys_obj


def main():
    deepseek_key = os.getenv("DEEPSEEK_API_KEY")
    if not deepseek_key:
        raise ValueError("运行生成评测需要设置 DEEPSEEK_API_KEY")

    with open(EVAL_DIR / "eval_dataset.json", "r", encoding="utf-8") as f:
        full_ds = {item["id"]: item for item in json.load(f)}
    subset = [full_ds[qid] for qid in TARGET_QUERY_IDS]

    judge_llm = ChatOpenAI(
        model_name="deepseek-chat",
        temperature=0.0,
        max_tokens=512,
        openai_api_key=deepseek_key,
        openai_api_base="https://api.deepseek.com",
    )

    print("=== 初始化 Baseline 系统 ===")
    base_sys = build_system(is_baseline=True)
    print("=== 初始化 Full Improved 系统 ===")
    imp_sys = build_system(is_baseline=False)

    records: List[Dict[str, Any]] = []
    for item in subset:
        print(f"\n[{item['id']}] ({item['category']}) {item['query']}")
        b_out = run_single_query_with_capture(base_sys, item["query"])
        b_score = judge_answer(judge_llm, item, b_out)
        print(
            f"  Baseline -> dishes={b_out['retrieved_dishes']} | ctx={b_out['non_empty_context']} ({b_out['context_chars']}c) | "
            f"F={b_score['faithfulness']} R={b_score['answer_relevancy']} C={b_score['completeness']} | {b_out['latency_s']:.2f}s"
        )

        i_out = run_single_query_with_capture(imp_sys, item["query"])
        i_score = judge_answer(judge_llm, item, i_out)
        print(
            f"  Improved -> dishes={i_out['retrieved_dishes']} | ctx={i_out['non_empty_context']} ({i_out['context_chars']}c) | "
            f"F={i_score['faithfulness']} R={i_score['answer_relevancy']} C={i_score['completeness']} | {i_out['latency_s']:.2f}s"
        )

        records.append({
            "id": item["id"],
            "category": item["category"],
            "query": item["query"],
            "ground_truth_dishes": item["ground_truth_dishes"],
            "baseline": {**b_out, "scores": b_score},
            "improved": {**i_out, "scores": i_score},
        })

    def summarize(side: str) -> Dict[str, float]:
        n = len(records)
        return {
            "faithfulness": sum(r[side]["scores"]["faithfulness"] for r in records) / n,
            "answer_relevancy": sum(r[side]["scores"]["answer_relevancy"] for r in records) / n,
            "completeness": sum(r[side]["scores"]["completeness"] for r in records) / n,
            "avg_score": sum(
                (
                    r[side]["scores"]["faithfulness"]
                    + r[side]["scores"]["answer_relevancy"]
                    + r[side]["scores"]["completeness"]
                )
                / 3.0
                for r in records
            )
            / n,
            "non_empty_context_rate": sum(1.0 if r[side]["non_empty_context"] else 0.0 for r in records) / n,
            "avg_e2e_latency_s": sum(r[side]["latency_s"] for r in records) / n,
        }

    summary = {"baseline": summarize("baseline"), "improved": summarize("improved")}
    out = {"subset_size": len(records), "summary": summary, "records": records}
    out_path = EVAL_DIR / "gen_eval_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    append_report(summary, len(records))
    print("\n=== 生成评测汇总 ===")
    print("Baseline:", summary["baseline"])
    print("Improved:", summary["improved"])
    print(f"Saved generation evaluation to {out_path}")


def append_report(summary: Dict[str, Any], n: int):
    report_path = EVAL_DIR / "EXPERIMENT_REPORT.md"
    b = summary["baseline"]
    im = summary["improved"]
    section = [
        "",
        f"## 三、端到端生成质量评测（{n} 条分层抽样，DeepSeek LLM-as-a-Judge）",
        "",
        "| 系统版本 | Faithfulness (1-5) | Relevancy (1-5) | Completeness (1-5) | Avg Score | 有效上下文率 | Avg E2E Latency (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Original C8 Baseline | {b['faithfulness']:.2f} | {b['answer_relevancy']:.2f} | {b['completeness']:.2f} | {b['avg_score']:.2f} | {b['non_empty_context_rate']*100:.1f}% | {b['avg_e2e_latency_s']:.2f} |",
        f"| Full Improved System | {im['faithfulness']:.2f} | {im['answer_relevancy']:.2f} | {im['completeness']:.2f} | {im['avg_score']:.2f} | {im['non_empty_context_rate']*100:.1f}% | {im['avg_e2e_latency_s']:.2f} |",
        "",
    ]
    with open(report_path, "a", encoding="utf-8") as f:
        f.write("\n".join(section))


if __name__ == "__main__":
    main()
