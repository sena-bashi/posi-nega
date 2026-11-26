import os
import json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    output_hidden_states=True
).eval()

# 修正1: リストの先頭要素 [0] を取得して整数(int)にする
pos_id = tokenizer.encode("pos", add_special_tokens=False)[0]
neg_id = tokenizer.encode("neg", add_special_tokens=False)[0]


def analyze_with_logit_lens(post: str) -> dict:
    messages = [
        {
            "role": "system",
            "content": "受け取った短文に対してポジティブかネガティブかの判定を行ってください。ポジティブなら'pos'、ネガティブなら'neg'をラベルとして返してください"
        },
        {"role": "user", "content": post}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        # 1. 実際の生成結果を取得
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=10,
            do_sample=False
        )
        # 修正2: [0] を指定して入力長以降のトークンだけを正しく切り出す
        input_len = model_inputs.input_ids.shape[1]
        new_tokens = generated_ids[0][input_len:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        # 2. Logit Lens用に順伝播を実行
        outputs = model(**model_inputs)
        hidden_states = outputs.hidden_states

    layer_analysis = []
    num_layers = len(hidden_states) - 1
    for layer_idx, h in enumerate(hidden_states):
        last_token_h = h[:, -1, :]
        # hidden_states の最後の要素は最終 norm 適用済みなので、二重にかけない
        if layer_idx == num_layers:
            normed_h = last_token_h
        else:
            normed_h = model.model.norm(last_token_h)
        logits = model.lm_head(normed_h)
        probs = F.softmax(logits, dim=-1)

        p_pos = probs[0, pos_id].item()
        p_neg = probs[0, neg_id].item()

        top_id = torch.argmax(probs, dim=-1).item()
        top_token = tokenizer.decode([top_id])

        layer_analysis.append({
            "layer": layer_idx,
            "p_pos": round(p_pos, 4),
            "p_neg": round(p_neg, 4),
            "top_token": top_token
        })

    return {
        "pred": response,
        "layers": layer_analysis
    }


if __name__ == "__main__":
    result = {}

    with open("data/posts.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    for post, ground_truth in data.items():
        analysis = analyze_with_logit_lens(post)
        pred = analysis["pred"]
        is_correct = (pred == ground_truth)

        # 全件をJSONに保存（誤判定かどうかを is_correct で区別）
        result[post] = {
            "ground_truth": ground_truth,
            "pred": pred,
            "is_correct": is_correct,
            "logit_lens": analysis["layers"]
        }

        if not is_correct:
            print(f"\n=== 誤判定: {post} (正解: {ground_truth} / 予測: {pred}) ===")
            for l in analysis["layers"]:
                if l["layer"] % 4 == 0 or l["layer"] >= 20:
                    print(f"Layer {l['layer']:02d} | pos: {l['p_pos']:.4f} | neg: {l['p_neg']:.4f} | top: {repr(l['top_token'])}")

    os.makedirs("output", exist_ok=True)
    output_path = "output/logit_lens_result_llm.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print(f"\n保存完了: {output_path} (全 {len(result)} 件)")