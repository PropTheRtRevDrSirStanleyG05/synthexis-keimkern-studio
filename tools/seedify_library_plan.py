#!/usr/bin/env python3
"""Delta-vs-flagship + functional-merge + hot/cold tier planner for the
seedified library (113 frontier-scenario models + 4 native additions).

Inputs: ~/workspace/seedify-library/prune-recommendation.json (162 keep).
Frontier scenario (a): prune generic-only >=3.5B (59 models), add Frontier-10.
Native four seeded at native bpw (sizes from docs/native-lowbit-models.md).
Nothing is deleted: pruned-from-hot != deleted; cold archive keeps everything.

Delta rule (measured, docs/seedify-compression-v3.md): XOR delta only pays
for same-geometry shared-base forks (factor 0.84); retrained generations
0.92-0.99 (not worth it). Different-size siblings cannot XOR at all --
tensor shapes differ -- so most siblings get factor 1.0 regardless of family.
"""
import json, os, sys, collections

ENTROPY = 0.910          # v3 measured
FORK = 0.84              # true fork, measured LFM2->LFM2-VL
RETRAINED = 0.95         # mid of measured 0.92-0.99; reported, not recommended
GENERIC = {'general','reasoning','coding','teacher','tool','multimodal',
           'legacy','fork','coding-agent','edge','open-data','omnimodal',
           'multilingual','flagship','agentic-coding'}
FRONTIER = [  # name, family, seed GB @3bpw, role
 ("Ornith-1.5-35B-A3B","Ornith",13.1,"coding-agent,MoE"),
 ("Qwen3.5-35B-A3B","Qwen",13.1,"general,MoE"),
 ("Gemma 4 26B-A4B","Gemma",9.5,"multimodal,MoE"),
 ("LFM2.5-24B-A2B","LFM",9.0,"tool,MoE"),
 ("GLM-4.7-Flash","GLM",11.7,"coding,MoE"),
 ("Nemotron-3-Nano-30B-A3B","Nemotron",11.5,"reasoning,MoE"),
 ("Granite 4.2-30B","Granite",11.0,"general"),
 ("MiniCPM5-15B-A2.5B","MiniCPM",5.6,"tool,MoE"),
 ("Phi-4 heretic","Phi",5.3,"reasoning"),
 ("RWKV-7 G1m 13.3B","RWKV",5.0,"recurrent"),
]
NATIVE = [  # name, family, native GB, role  (native bpw, not 3bpw)
 ("Ternary Bonsai 2.5 27B heretic","Bonsai/PrismML",5.93,"coding-agent,native-ternary"),
 ("Maple-Preview 20B-A1B","Maple/DeepGrove",5.45,"reasoning,MoE,native-ternary"),
 ("Ternary Bonsai 2 9B","Bonsai/PrismML",2.00,"edge,multimodal,native-ternary"),
 ("BitNet b1.58 2B4T","BitNet/Microsoft",0.70,"edge,native-ternary"),
]
# Same-geometry shared-base groups in the keep list: (base, [siblings], factor, why)
# Base stored full; siblings stored as XOR delta vs base. Geometry = params_b
# equal (proxy; verify tensor shapes at seedify time before applying).
DELTA_GROUPS = [
 ("ShieldGemma 9B", ["TxGemma 9B"], FORK, "both Gemma-2-9B fine-tunes"),
 ("OpenBioLLM-8B", ["Dolphin-3.0-Llama-3.1-8B","Stheno / roleplay 8B forks",
                    "Llama Guard 3 8B"], FORK, "all Llama-3.1-8B fine-tunes; base itself pruned generic, one fork becomes delta base"),
 ("BioMistral-7B", ["SaulLM-7B","Mathstral 7B"], FORK, "Mistral-7B fine-tunes"),
 ("ShieldGemma 2 4B", ["MedGemma 1.5 4B"], FORK, "Gemma-3-4B fine-tunes"),
 ("Gemma 2 2B", ["TxGemma 2B"], FORK, "Gemma-2-2B fine-tune"),
 ("StableLM-3B", ["StableZephyr-3B","StableCode-3B"], FORK, "StableLM-3B fine-tunes"),
 ("Nemotron-H 8B", ["Nemotron Safety Guard 8B"], FORK, "Nemotron-H fine-tune (verify geometry)"),
 ("Falcon-Mamba-7B", ["Falcon-H1-7B"], RETRAINED, "different arch (Mamba vs hybrid): shapes likely differ, delta probably inapplicable"),
 ("RWKV-7 G1m 7.2B", [], RETRAINED, "siblings are different sizes: no XOR possible"),
]
NICHE = {'medical','therapeutics','safety-classifier','document-OCR','OCR',
         'audio','speech','regional','Korean','SEA','Vietnamese','EU','legal',
         'proof','math','translation','vision-safety','roleplay','uncensored',
         'extraction','specialist','realtime','video','generation','domain',
         'constant-state','diffusion-LM','RAG','fill-in-middle','vision'}

def roles(m): return set(m['role'].replace(' ','').split(','))

def build(libdir):
    keep = json.load(open(os.path.join(libdir,'prune-recommendation.json')))['keep']
    models = [dict(m, tier_src='keep') for m in keep
              if not (m['params_b'] >= 3.5 and roles(m) <= GENERIC)]
    kept_names={m['name'] for m in models}
    pruned = [m for m in keep if m['name'] not in kept_names]
    for name, fam, gb, role in FRONTIER:
        models.append(dict(name=name, family=fam, seed_gb_3bpw=gb, role=role,
                           params_b=gb*8/3, heretic='unknown',
                           source_repo='frontier-addition', tier_src='frontier'))
    for name, fam, gb, role in NATIVE:
        models.append(dict(name=name, family=fam, seed_gb_3bpw=gb, role=role,
                           params_b=gb*8/1.76, heretic='yes' if 'heretic' in name else 'unknown',
                           source_repo='native-addition', tier_src='native'))
    return models, pruned

def delta_plan(models):
    by = {m['name']: m for m in models}
    rows, saved_rec, saved_gross = [], 0.0, 0.0
    for base, sibs, factor, why in DELTA_GROUPS:
        for s in sibs:
            if s not in by or base not in by: continue
            gb = by[s]['seed_gb_3bpw'] * ENTROPY
            save = gb * (1 - factor)
            saved_gross += save
            if factor <= 0.90: saved_rec += save
            rows.append(dict(sibling=s, base=base, factor=factor,
                             entropy_gb=round(gb,3), saved_gb=round(save,3),
                             recommended=factor <= 0.90, why=why))
    return rows, saved_rec, saved_gross

def value(m):
    """Hot-set priority: frontier/native first, then unique niche, then edge
    floor (small = cheap diversity), generic siblings last. Per-GB density
    breaks ties so 50GB keeps breadth across companies."""
    r = roles(m)
    if m['tier_src'] == 'native': base = 100
    elif m['tier_src'] == 'frontier': base = 90
    elif r & NICHE: base = 70
    elif m['seed_gb_3bpw'] < 0.7: base = 60   # edge floor
    else: base = 40
    return base + min(20.0, 2.0 / max(m['seed_gb_3bpw'], 0.05))

def hot_set(models, budget_gb):
    """Phased fill: (1) native four (native quality, cheap), (2) frontier
    flagships until 70% of budget (intelligence ceiling; Frontier-10+native
    alone is ~99GB entropy-coded, so 100GB cannot hold all + niche),
    (3) niche/edge by value density, family cap 3, (4) leftover fill."""
    cost = lambda m: m['seed_gb_3bpw'] * ENTROPY
    hot, used, fam = [], 0.0, collections.Counter()
    def take(m):
        nonlocal used
        hot.append(m); used += cost(m); fam[m['family']] += 1
    for m in sorted([m for m in models if m['tier_src']=='native'],
                    key=lambda m: -value(m)):
        if used + cost(m) <= budget_gb: take(m)
    order = {n:i for i,(n,_,_,_) in enumerate(FRONTIER)}  # ceiling-first
    for m in sorted([m for m in models if m['tier_src']=='frontier'],
                    key=lambda m: order[m['name']]):
        if used + cost(m) <= 0.70 * budget_gb: take(m)
    rest = sorted([m for m in models if m not in hot],
                  key=lambda m: -(value(m) / (0.3 + cost(m))))
    for m in rest:
        if used + cost(m) <= budget_gb and fam[m['family']] < 3: take(m)
    for m in rest:
        if m not in hot and used + cost(m) <= budget_gb: take(m)
    cold = [m for m in models if m not in hot]
    return hot, cold, used

def cold_class(m):
    """must-keep: heretic/abliterated (may vanish), unknown source, or native
    (cheap, irreplaceable form). re-downloadable: known official source --
    but the SEEDIFIED form is still archived cold; only the source download
    is re-fetchable, re-seedifying costs CPU-hours."""
    if m['tier_src'] == 'native': return 'must-keep'
    if m.get('heretic') == 'yes': return 'must-keep'
    if m.get('source_repo') in ('UNKNOWN', None): return 'must-keep'
    return 're-downloadable-source'

def main():
    libdir = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1
                                 else '~/workspace/seedify-library')
    models, pruned = build(libdir)
    raw = sum(m['seed_gb_3bpw'] for m in models)
    ent = raw * ENTROPY
    rows, saved_rec, saved_gross = delta_plan(models)
    out = dict(models=len(models), pruned_generic=len(pruned),
               raw_gb=round(raw,1), entropy_gb=round(ent,1),
               delta_rows=rows, delta_saved_recommended_gb=round(saved_rec,2),
               delta_saved_gross_gb=round(saved_gross,2),
               after_delta_gb=round(ent - saved_rec,1))
    for budget in (100, 50):
        hot, cold, used = hot_set(models, budget)
        out[f'hot{budget}'] = dict(
            hot_models=len(hot), hot_gb=round(used,1),
            hot_families=len(set(m['family'] for m in hot)),
            cold_models=len(cold),
            cold_gb=round(sum(m['seed_gb_3bpw'] for m in cold)*ENTROPY - saved_rec,1),
            cold_must_keep_gb=round(sum(m['seed_gb_3bpw'] for m in cold
                                        if cold_class(m)=='must-keep')*ENTROPY,1),
            cold_redownloadable_gb=round(sum(m['seed_gb_3bpw'] for m in cold
                                             if cold_class(m)!='must-keep')*ENTROPY,1),
            hot_names=[m['name'] for m in hot])
    # Functional merging: pruned generics + cold originals are functionally
    # covered by a hot frontier/native expert (distillation target), but the
    # originals are KEPT in cold archive (no distill-delete).
    out['cold_archive_if_library_kept'] = dict(
        pruned_generic_models=len(pruned),
        pruned_generic_entropy_gb=round(sum(m['seed_gb_3bpw'] for m in pruned)*ENTROPY,1),
        note='add to cold_gb for total archive; hot set unchanged')
    out['merge_clusters'] = [
        dict(expert=e, covers=c, originals_cold_entropy_gb=round(g*ENTROPY,1))
        for e, c, g in [
            ('Ornith-1.5-35B-A3B + Bonsai 2.5 27B heretic','coding-agent generics',
             sum(m['seed_gb_3bpw'] for m in pruned if roles(m)&{'coding','coding-agent'})),
            ('Qwen3.5-35B-A3B + Maple-Preview','general/reasoning generics',
             sum(m['seed_gb_3bpw'] for m in pruned if roles(m)&{'general','reasoning'})),
            ('Gemma 4 26B-A4B','multimodal generics',
             sum(m['seed_gb_3bpw'] for m in pruned if 'multimodal' in roles(m))),
            ('LFM2.5-24B-A2B + MiniCPM5-15B','tool/agent generics',
             sum(m['seed_gb_3bpw'] for m in pruned if 'tool' in roles(m))),
        ]]
    print(json.dumps(out, indent=1))
    return out

if __name__ == '__main__':
    main()
