def allocate_k(families, candidates, k, rng):
    if not families:
        return []
    positions = {c.id: i for i, c in enumerate(candidates)}
    order = sorted(families, key=lambda f: int(f.id[1:]))
    rng.shuffle(order)
    members = {f.id: sorted(f.members, key=positions.__getitem__) for f in order}
    tasks, used = [], set()

    def append(family, cid):
        variant = 1 + sum(t["family_id"] == family.id and t["candidate_id"] == cid for t in tasks)
        tasks.append({"family_id": family.id, "candidate_id": cid, "variant_index": variant})
        used.add(cid)

    for family in order:
        if len(tasks) >= k:
            break
        append(family, members[family.id][0])
    while len(tasks) < k:
        options = [(f, next((cid for cid in members[f.id] if cid not in used), None)) for f in order]
        options = [(f, cid) for f, cid in options if cid is not None]
        if options:
            family, cid = rng.choice(options)
        else:
            family = rng.choice(order)
            cid = members[family.id][0]
        append(family, cid)
    return tasks
