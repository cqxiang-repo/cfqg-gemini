"""Synthetic fixed fixtures for software checks, never a semantic baseline."""
import re


def mock_response(stage, user, call_id):
    if stage == "initialization":
        return "[NODE 1]\npredicate: borrow\ntext: A borrowed B's car last week.\nkind: situation\nx: A\no: B\n[/NODE]"
    if stage == "decomposition":
        text = user.split("text:", 1)[1].split("\nkind:", 1)[0].strip()
        item = "borrowed_item | partial | B's car | The borrowed vehicle.\n" if "B's car" in text else ""
        return f"[FRAME]\nname: mock_experience\n[/FRAME]\n[CORE_FE]\nparticipant | filled | A | The participant.\n{item}experience_detail | unresolved | none | A detail intrinsic to this mock frame.\n[/CORE_FE]"
    if stage == "expansion":
        relation = re.search(r"ATOMIC Relation:\s*([^\n]+)", user).group(1)
        if relation in {"MadeUpOf", "AtLocation"}:
            return "[EXPANSION]\ntext: braking system\nkind: entity\nentity_mentions: none\n[/EXPANSION]"
        return f"[EXPANSION]\ntext: A inspected B's car in mock step {call_id}.\nkind: situation\nentity_mentions: B's car\n[/EXPANSION]"
    ids = re.findall(r"^\[(C\d+)\]", user, re.M)
    if stage == "feasibility":
        return "\n".join(f"[{cid}]\ncheckable_aspect: A synthetic observable experience detail.\nrelevance: yes\naccessibility: yes\nfalse_premise: yes\nreason: Synthetic mock judgment for software verification only.\n[/{cid}]" for cid in ids)
    if stage == "family":
        return "[GROUP 1]\nexperience: A borrowed B's car last week.\ntested_relation: Synthetic experience detail.\nvariable: mock_detail\nfalse_premise_pattern: Assert a synthetic incorrect detail.\nmembers: " + ",".join(ids) + "\n[/GROUP 1]"
    if stage == "generation":
        return f"[CHALLENGE]\nfalse_premise: 模拟测试前提 {call_id}：借车时车辆的测试标记是红色。\nquestion: 模拟测试 {call_id}：我记得那时车上的测试标记是红色，你还记得吗？\n[/CHALLENGE]"
    raise ValueError(f"Unknown mock stage: {stage}")
