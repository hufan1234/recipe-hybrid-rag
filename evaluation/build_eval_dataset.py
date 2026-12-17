"""
构建第8章食谱RAG系统评测数据集（60条，4类各15条）
基于 data/C8/cook 真实菜谱程序化校验 ground_truth_dishes 与参考事实点
"""

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

C8_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = C8_DIR / "data" / "cook"
sys.path.insert(0, str(C8_DIR))

from rag_modules.data_preparation import DataPreparationModule


def build_dataset() -> List[Dict[str, Any]]:
    dp = DataPreparationModule(str(DATA_DIR), enable_contextual_chunking=False)
    docs = dp.load_documents()
    docs_by_name = {d.metadata["dish_name"]: d for d in docs}
    all_names = set(docs_by_name.keys())

    dataset: List[Dict[str, Any]] = []

    # 1. detail (15条)：具体菜品教程问答（含长文档 戚风蛋糕、牛排、基础牛奶面包）
    detail_specs = [
        ("D01", "宫保鸡丁怎么做？", "宫保鸡丁", ["去骨切丁加盐老抽料酒淀粉葱姜水腌制1小时", "先小火焙香干辣椒和花椒", "用热水焖煮，最后水淀粉勾芡并淋芝麻油"]),
        ("D02", "戚风蛋糕怎么烤才容易成功？", "戚风蛋糕", ["使用铝合金阳极模具（不能用不沾模具）", "egg/蛋白打发与低筋面粉翻拌", "6寸用3个鸡蛋、白糖50g、食用油25g、牛奶30g、低筋面粉50g"]),
        ("D03", "煎牛排的详细步骤是什么？", "牛排", ["高温烹饪形成焦香外壳", "搭配橄榄油、黄油、海盐、黑胡椒、大蒜及迷迭香/百里香", "通过烹饪手法控制熟度"]),
        ("D04", "基础牛奶面包完整制作流程是什么？", "基础牛奶面包", ["使用高筋或中筋面粉（避免低筋面粉）", "干酵母、盐、奶制品与黄油/玉米油", "预计制作时长约200分钟"]),
        ("D05", "咖喱炒蟹的详细做法是什么？", "咖喱炒蟹", ["肉蟹掀盖对半砍开，切口和蟹钳蘸生粉，蟹盖撒5g生粉", "需要肉蟹、咖喱块、洋葱、椰浆、鸡蛋、大蒜", "先煎蟹后炒洋葱大蒜并加水、咖喱块、椰浆、蛋液"]),
        ("D06", "鱼香肉丝怎么炒才正宗？", "鱼香肉丝", ["里脊肉200g配胡萝卜、青椒、木耳", "先制作腌料（生抽、料酒、蛋清、淀粉）和香碗汁（醋、白糖、生抽、淀粉等）", "豆瓣酱15g配姜葱蒜爆香"]),
        ("D07", "糖醋排骨的具体做法和步骤？", "糖醋排骨", ["排骨300g冷水加姜片焯水并用开水洗净", "配料含白砂糖30g、番茄酱10g、香醋5ml、生抽老抽蚝油五香粉", "炒糖色或炸制后收汁撒芝麻"]),
        ("D08", "水煮鱼怎么制作？", "水煮鱼", ["巴沙鱼500g解冻切片，配蔬菜300-500g", "红油豆瓣酱40g、藤椒油10ml、白胡椒粉、菜籽油", "鱼肉腌制后煮制并泼热油激香"]),
        ("D09", "可乐鸡翅详细步骤是什么？", "可乐鸡翅", ["鸡翅10-12只，可乐500ml", "冰鲜鸡翅冷水加姜片料酒焯水，生抽腌10分钟", "两面煎金黄后倒可乐煮沸撇浮沫，加葱结、生抽、老抽、盐、白糖焖煮收汁"]),
        ("D10", "提拉米苏不用烤箱怎么做？", "提拉米苏", ["马斯卡彭芝士450g、手指饼干1包、浓缩咖啡350ml、无菌鸡蛋4个、朗姆酒35ml", "蛋白加糖湿性打发，蛋黄加糖与芝士朗姆酒拌匀后再与蛋白混合", "手指饼干浸湿咖啡液与芝士液交替铺层"]),
        ("D11", "皮蛋瘦肉粥用电饭锅怎么煮？", "皮蛋瘦肉粥", ["大米150ml加饮用水1升，皮蛋2颗，瘦肉100g", "瘦肉加10ml食用油揉搓均匀", "皮蛋分离蛋白蛋黄处理后放入电饭锅煮制"]),
        ("D12", "地三鲜怎么烧才好吃？", "地三鲜", ["茄子100g、土豆150g、尖椒3-4个、淀粉20g", "土豆煎炸约3分钟至8分熟金黄，茄子煎炸约40秒至7分熟", "豆瓣酱20ml、生抽10ml、盐、糖翻炒勾芡"]),
        ("D13", "油焖大虾的详细教程是什么？", "油焖大虾", ["黑虎虾或明虾10只，剪虾枪虾须挑虾线", "先用三成热油炸花椒葱姜制作料油", "煎虾摁虾头后加姜米、黄酒30g、水、盐、冰糖焖煮，最后过滤收汁浇葱油"]),
        ("D14", "麻婆豆腐怎么做出特色风味？", "麻婆豆腐", ["内脂豆腐1盒、咸鸭蛋1枚、五花肉20-30g", "咸鸭蛋去除蛋黄保留蛋白捣碎", "大蒜生姜小米椒蒜蓉辣酱花椒炒香调味"]),
        ("D15", "手抓饼在家怎么从零和面制作？", "手抓饼", ["面粉200g先加开水100ml搅拌成絮状再加冷水50ml揉面静置20分钟", "擀薄抹油撒盐卷成蜗牛状松弛10分钟", "小火煎至两面金黄起泡，可夹煎蛋生菜火腿芝士片"]),
    ]

    for qid, query, dish, refs in detail_specs:
        assert dish in all_names, f"Missing dish {dish}"
        dataset.append({
            "id": qid,
            "category": "detail",
            "query": query,
            "ground_truth_dishes": [dish],
            "expected_filters": {},
            "reference_points": refs,
        })

    # 2. ingredient_step (15条)：精准原料用量/步骤/技巧问答
    ing_specs = [
        ("I01", "做咖喱炒蟹需要准备哪些食材？每份用量是多少？", "咖喱炒蟹", ["肉蟹1只(约300g)、咖喱块15g、椰浆100ml、鸡蛋1个、洋葱200g、大蒜5瓣、生粉"]),
        ("I02", "戚风蛋糕6寸配方需要多少鸡蛋、低筋面粉和白糖？", "戚风蛋糕", ["6寸为3份：鸡蛋3个、白糖50g、食用油25g、牛奶30g、低筋面粉50g"]),
        ("I03", "微波葱姜黑鳕鱼需要用到什么工具和多少ml酱油？", "微波葱姜黑鳕鱼", ["工具需要密封袋", "每2份需要酱油25mL（以及料酒5mL、芝麻油2mL、花生油50mL）"]),
        ("I04", "凉拌金针菇要焯水煮几分钟？调味料有哪些？", "凉拌金针菇", ["大火烧开后煮1-2分钟至金针菇变软", "调味料：小葱5g、大蒜2瓣、生抽15ml、醋10ml、可选白糖3g/香油5ml/辣椒油5ml"]),
        ("I05", "酸辣土豆丝怎么防止炒的时候粘在一起？", "酸辣土豆丝", ["切好的土豆丝用清水清洗去除多余淀粉，再焯水10秒沥干"]),
        ("I06", "番茄牛肉蛋花汤的牛肉要怎么腌制？需要多少克牛肉？", "番茄牛肉蛋花汤", ["牛肉用量150g/人", "牛肉切成薄片后加盐、胡椒粉腌制15-20分钟"]),
        ("I07", "做奶茶的时候红茶包要用多少沸水冲泡、等待多长时间？", "奶茶", ["袋泡红茶2包加入180-200mL沸水", "等待20-30分钟，再加奶粉11-12g和砂糖5-7g"]),
        ("I08", "杨枝甘露里用什么代替西谷米？需要浸泡多久？", "杨枝甘露", ["用奇亚籽（24g）代替西谷米", "奇亚籽泡牛奶（50ml）10分钟"]),
        ("I09", "空气炸锅鸡翅中需要设置多少度烤多久？", "空气炸锅鸡翅中", ["自然解冻20分钟后，空气炸锅200°C烤10分钟（翻面再烤等共约17分钟）"]),
        ("I10", "空气炸锅羊排腌制和下锅各需要几分钟？用什么调味料？", "空气炸锅羊排", ["准备5分钟+腌制20分钟+下锅15分钟", "黑椒混合牛排调味料5g、蒜蓉酱20g（可选黄油10g或烧烤料20g）"]),
        ("I11", "地三鲜里的土豆和茄子分别要煎炸多长时间？", "地三鲜", ["土豆煎炸约3分钟至8分熟呈金黄色", "茄子煎炸约40秒至7分熟呈金黄色"]),
        ("I12", "简易红烧肉一份用多少五花肉和开水？为什么要冷冻五花肉？", "简易红烧肉", ["猪五花肉约3~4斤、开水600ml-900ml", "冷冻半小时更容易切块"]),
        ("I13", "提拉米苏里马斯卡彭芝士、浓缩咖啡和朗姆酒各自用量是多少？", "提拉米苏", ["马斯卡彭芝士450g、放凉浓缩咖啡350ml、朗姆酒35ml"]),
        ("I14", "基础牛奶面包可以用低筋面粉吗？为什么不建议用复方奶粉？", "基础牛奶面包", ["避免使用低筋面粉，应使用高筋或中筋面粉", "不要使用成人奶粉或婴儿奶粉等复方奶粉，因为化学性质不稳定"]),
        ("I15", "微波炉蛋糕为什么必须加泡打粉？面粉和泡打粉各多少克？", "微波炉蛋糕", ["不加泡打粉吃着像饼", "面粉15g、泡打粉2.5g、鸡蛋1个、糖10-15g、盐1g"]),
    ]

    for qid, query, dish, refs in ing_specs:
        assert dish in all_names, f"Missing dish {dish}"
        dataset.append({
            "id": qid,
            "category": "ingredient_step",
            "query": query,
            "ground_truth_dishes": [dish],
            "expected_filters": {},
            "reference_points": refs,
        })

    # 3. semantic_recommend (15条)：不直接点出菜名，按食材/厨具/场景检索（程序化校验真实匹配菜品集合）
    def match_dishes(predicate: Callable[[Any], bool]) -> List[str]:
        return sorted(d.metadata["dish_name"] for d in docs if predicate(d))

    sem_specs = [
        (
            "S01",
            "只有微波炉的话，有什么快手早餐或点心可以做？",
            lambda d: "微波炉" in d.page_content and d.metadata["category"] in {"早餐", "甜品", "主食"},
            ["匹配使用微波炉制作的早餐/甜品/主食菜谱（如微波炉蛋糕、微波炉荷包蛋、太阳蛋、牛奶燕麦等）"],
        ),
        (
            "S02",
            "家里买了空气炸锅，想做羊排或鸡翅类的肉食菜谱",
            lambda d: "空气炸锅" in d.page_content and any(k in d.metadata["dish_name"] for k in ["羊排", "鸡翅", "鸡"]),
            ["包含空气炸锅羊排、空气炸锅鸡翅中、甜辣烤全翅、空气炸锅照烧鸡饭"],
        ),
        (
            "S03",
            "想吃咖喱味的料理，有哪些海鲜或牛肉菜谱可选？",
            lambda d: "咖喱" in d.metadata["dish_name"],
            ["包含咖喱炒蟹、咖喱肥牛、巴基斯坦牛肉咖喱、日式咖喱饭"],
        ),
        (
            "S04",
            "冰箱里只剩西葫芦和鸡蛋了，能做什么菜？",
            lambda d: "西葫芦" in d.page_content and "鸡蛋" in d.page_content,
            ["包含西葫芦炒鸡蛋、韩式拌饭"],
        ),
        (
            "S05",
            "家里有很多豆腐，想做一道下饭菜或者豆腐汤",
            lambda d: "豆腐" in d.metadata["dish_name"],
            ["包含麻婆豆腐、凉拌豆腐、脆皮豆腐、葱煎豆腐、昂刺鱼豆腐汤、西红柿豆腐汤羹等"],
        ),
        (
            "S06",
            "买了些黑虎虾或大虾，有什么家常虾类菜谱推荐？",
            lambda d: "虾" in d.metadata["dish_name"],
            ["包含油焖大虾、蒜蓉虾、白灼虾、干煎阿根廷红虾、芥末黄油罗氏虾、蒜香黄油虾、小龙虾等"],
        ),
        (
            "S07",
            "想吃鸡翅，有哪些不同口味的做法？",
            lambda d: "鸡翅" in d.metadata["dish_name"],
            ["包含可乐鸡翅、烤鸡翅、甜辣烤全翅、空气炸锅鸡翅中"],
        ),
        (
            "S08",
            "家里买了茄子，有哪些家常茄子做法？",
            lambda d: "茄子" in d.metadata["dish_name"],
            ["包含炒茄子、红烧茄子、鱼香茄子、烤茄子、茄子炖土豆、蒲烧茄子、茄子肉煎饼"],
        ),
        (
            "S09",
            "买了一块猪排骨，除了炖汤还能怎么做？",
            lambda d: "排骨" in d.metadata["dish_name"] and d.metadata["category"] != "汤品",
            ["包含糖醋排骨、土豆炖排骨、酱排骨、醉排骨"],
        ),
        (
            "S10",
            "夏天想喝加冰块的清爽冷饮或特调饮品，有哪些推荐？",
            lambda d: "冰块" in d.page_content and d.metadata["category"] in {"饮品", "甜品"},
            ["包含杨枝甘露、Mojito莫吉托、可乐桶、长岛冰茶、百香果橙子特调、菠萝咖啡特调等"],
        ),
        (
            "S11",
            "手头有淡奶油，能做什么甜品或汤？",
            lambda d: "淡奶油" in d.page_content and d.metadata["category"] in {"甜品", "汤品"},
            ["包含奶油蘑菇汤、咖啡椰奶冻、奥利奥冰淇淋、烤蛋挞、芋泥雪媚娘、英式司康、酸奶意式奶冻"],
        ),
        (
            "S12",
            "买了一盒马斯卡彭芝士或奶酪，有什么菜谱用到它？",
            lambda d: "奶酪" in d.page_content or "马斯卡彭" in d.page_content,
            ["包含提拉米苏、奶酪培根通心粉、英式司康"],
        ),
        (
            "S13",
            "用速冻饺子或速冻馄饨，怎么煮更好吃？",
            lambda d: any(k in d.metadata["dish_name"] for k in ["速冻水饺", "速冻馄饨", "速冻汤圆"]),
            ["包含速冻水饺、速冻馄饨、速冻汤圆"],
        ),
        (
            "S14",
            "想吃川味麻辣或者重口味的菜，有哪些经典做法？",
            lambda d: any(k in d.metadata["dish_name"] for k in ["水煮鱼", "水煮肉片", "麻婆豆腐", "宫保鸡丁", "麻辣香锅", "口水鸡"]),
            ["包含水煮鱼、水煮肉片、麻婆豆腐、宫保鸡丁、麻辣香锅、口水鸡"],
        ),
        (
            "S15",
            "家里只有土豆和青椒或酸辣调料，适合做什么快手菜？",
            lambda d: "土豆" in d.metadata["dish_name"] and d.metadata["category"] == "素菜",
            ["包含酸辣土豆丝、茄子炖土豆、地三鲜等素菜土豆做法"],
        ),
    ]

    for qid, query, pred, refs in sem_specs:
        gt = match_dishes(pred)
        assert len(gt) > 0, f"Empty ground truth for {qid}"
        dataset.append({
            "id": qid,
            "category": "semantic_recommend",
            "query": query,
            "ground_truth_dishes": gt,
            "expected_filters": {},
            "reference_points": refs,
        })

    # 4. metadata_filter (15条)：显式分类/难度约束查询（包含 半成品 新增分类）
    meta_specs = [
        ("M01", "推荐几道简单的素菜", {"category": "素菜", "difficulty": "简单"}, None),
        ("M02", "有哪些非常简单的素菜可以凉拌？", {"category": "素菜", "difficulty": "非常简单"}, lambda d: "凉拌" in d.metadata["dish_name"]),
        ("M03", "推荐几道中等难度的汤品", {"category": "汤品", "difficulty": "中等"}, None),
        ("M04", "有哪些非常简单的早餐推荐？", {"category": "早餐", "difficulty": "非常简单"}, None),
        ("M05", "想做一道困难的水产，比如蟹或鱼有什么？", {"category": "水产", "difficulty": "困难"}, lambda d: any(k in d.metadata["dish_name"] for k in ["蟹", "鱼"])),
        ("M06", "推荐几道简单的饮品", {"category": "饮品", "difficulty": "简单"}, None),
        ("M07", "有哪些简单的半成品做法？", {"category": "半成品", "difficulty": "简单"}, None),
        ("M08", "推荐几道中等难度的半成品，比如羊排或蛋挞", {"category": "半成品", "difficulty": "中等"}, lambda d: any(k in d.metadata["dish_name"] for k in ["羊排", "蛋挞", "凉皮"])),
        ("M09", "有哪些简单的调料配方？", {"category": "调料", "difficulty": "简单"}, None),
        ("M10", "推荐几道困难的甜品，比如提拉米苏或奶冻", {"category": "甜品", "difficulty": "困难"}, lambda d: any(k in d.metadata["dish_name"] for k in ["提拉米苏", "奶冻", "雪媚娘"])),
        ("M11", "有哪些非常困难的主食挑战？", {"category": "主食", "difficulty": "非常困难"}, None),
        ("M12", "推荐几道中等难度的荤菜，适合下饭的鸡翅或红烧肉", {"category": "荤菜", "difficulty": "中等"}, lambda d: any(k in d.metadata["dish_name"] for k in ["鸡翅", "红烧肉", "豆腐", "牛肉"])),
        ("M13", "有哪些简单的汤品推荐？", {"category": "汤品", "difficulty": "简单"}, None),
        ("M14", "推荐几道非常简单的饮品", {"category": "饮品", "difficulty": "非常简单"}, None),
        ("M15", "有哪些困难的荤菜，比如排骨或鸡丁？", {"category": "荤菜", "difficulty": "困难"}, lambda d: any(k in d.metadata["dish_name"] for k in ["排骨", "鸡丁", "肉丝"])),
    ]

    for qid, query, exp_filters, extra_pred in meta_specs:
        gt = match_dishes(
            lambda d, ef=exp_filters, ep=extra_pred: (
                all(d.metadata.get(k) == v for k, v in ef.items())
                and (ep(d) if ep is not None else True)
            )
        )
        assert len(gt) > 0, f"Empty ground truth for {qid} ({exp_filters})"
        dataset.append({
            "id": qid,
            "category": "metadata_filter",
            "query": query,
            "ground_truth_dishes": gt,
            "expected_filters": exp_filters,
            "reference_points": [f"满足过滤条件 {exp_filters}，共 {len(gt)} 道候选菜谱"],
        })

    assert len(dataset) == 60, f"Expected 60 items, got {len(dataset)}"
    for item in dataset:
        assert item["ground_truth_dishes"], f"Empty ground_truth_dishes in {item['id']}"
        for dish in item["ground_truth_dishes"]:
            assert dish in all_names, f"Dish {dish} in {item['id']} not found in dataset"

    return dataset


if __name__ == "__main__":
    ds = build_dataset()
    out_path = Path(__file__).resolve().parent / "eval_dataset.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ds, f, ensure_ascii=False, indent=2)

    from collections import Counter
    counts = Counter(item["category"] for item in ds)
    print(f"Saved {len(ds)} queries to {out_path}")
    print("Category distribution:", dict(counts))
    for cat in ["detail", "ingredient_step", "semantic_recommend", "metadata_filter"]:
        subset = [x for x in ds if x["category"] == cat]
        avg_gt = sum(len(x["ground_truth_dishes"]) for x in subset) / len(subset)
        print(f"  {cat}: {len(subset)} queries, avg ground_truth_dishes = {avg_gt:.2f}")
