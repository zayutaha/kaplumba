import json

# Source prompts from heldout pool
source_file = "/Users/zayaantaha/coding/kaplumba/spec/splash-drafter-data-200k/evidence/prompts_heldout10.jsonl"

selected_ids = {
    "train_1225", "train_2190", "train_1029", "train_1358",
    "train_0800", "train_2355", "train_0614", "train_0496",
    "train_1036", "train_2133", "train_2051", "train_1246"
}

prompts_by_id = {}
with open(source_file, "r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d["id"] in selected_ids:
            prompts_by_id[d["id"]] = d

out_prompts = []

# Interleave across 3 domains: study_science, general_chat, longform_writing
ordered_ids = [
    # Round 1
    "train_1225", "train_0800", "train_1036",
    # Round 2
    "train_2190", "train_2355", "train_2133",
    # Round 3
    "train_1029", "train_0614", "train_2051",
    # Round 4
    "train_1358", "train_0496", "train_1246"
]

for pid in ordered_ids:
    p = prompts_by_id[pid]
    user_msgs = [m["content"] for m in p["messages"] if m["role"] == "user"]
    
    # Add second turn if only 1 turn exists
    if pid == "train_1358":
        user_msgs.append("Can you give three everyday examples that illustrate how bones protect vital organs in the human body?")
    elif pid == "train_0496":
        user_msgs.append("Can you elaborate on how the protagonist resolved the central conflict in the story?")
        
    out_prompts.append({
        "id": p["id"],
        "domain": p["domain"],
        "turns": len(user_msgs),
        "user_messages": user_msgs
    })

with open("out/prompts.jsonl", "w", encoding="utf-8") as f:
    for p in out_prompts:
        f.write(json.dumps(p) + "\n")

print(f"Wrote {len(out_prompts)} prompts to out/prompts.jsonl")
for idx, p in enumerate(out_prompts, 1):
    print(f"  {idx}. {p['id']} ({p['domain']}): {p['turns']} turns")
