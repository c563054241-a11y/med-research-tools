"""meta 分析：固定效应模型（逆方差加权）效应量合并。"""

import math


def pool_fixed_effect(effects, standard_errors):
    """合并效应量，返回合并效应、标准误、95% 置信区间和 z 值。"""
    if len(effects) != len(standard_errors) or not effects:
        raise ValueError("effects 与 standard_errors 长度须一致且非空")
    if any(se <= 0 for se in standard_errors):
        raise ValueError("标准误必须大于 0")

    weights = [1.0 / se ** 2 for se in standard_errors]
    total_weight = sum(weights)
    pooled = sum(w * e for w, e in zip(weights, effects)) / total_weight
    pooled_se = math.sqrt(1.0 / total_weight)
    margin = 1.96 * pooled_se
    return {
        "pooled_effect": pooled,
        "standard_error": pooled_se,
        "ci_95": (pooled - margin, pooled + margin),
        "z": pooled / pooled_se,
    }


if __name__ == "__main__":
    # 示例数据：3 项研究的效应量及其标准误
    example_effects = [0.20, 0.35, 0.10]
    example_ses = [0.08, 0.12, 0.06]
    result = pool_fixed_effect(example_effects, example_ses)
    print(f"合并效应量: {result['pooled_effect']:.4f}")
    print(f"标准误: {result['standard_error']:.4f}")
    print(f"95% CI: ({result['ci_95'][0]:.4f}, {result['ci_95'][1]:.4f})")
    print(f"z 值: {result['z']:.4f}")
