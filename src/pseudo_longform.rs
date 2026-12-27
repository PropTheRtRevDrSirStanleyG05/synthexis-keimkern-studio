//! Gap-closure composition engines (2026-12-18): novel long-form,
//! opinion/reasoning scaffolds, creative writing, multi-hop graph
//! reasoning, and broader code generation for the Pseudo-AI tier.
//!
//! Honesty contract: factual long-form is grounded in supplied /
//! retrieved sources with citations; without sources it composes an
//! analytic scaffold (questions, mechanisms, trade-offs) and says so
//! instead of inventing facts. Opinion answers are multi-perspective
//! argument graphs with conditional recommendations, never a single
//! asserted "view". Creative output is openly generative template
//! composition seeded by the prompt. No LLM-parity claim.
//! Every answer still passes the CfC+DEQ brain finalize bottleneck
//! in cascade/API before output.

use std::collections::{HashMap, HashSet, VecDeque};

pub fn resident_bytes() -> usize { 8192 + 16384 } // + KB/analogy/grammar tables

fn lower(q: &str) -> String { q.to_lowercase() }
fn hash_seed(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}
fn pick<'a>(seed: u64, salt: u64, xs: &[&'a str]) -> &'a str {
    xs[((seed ^ salt.wrapping_mul(0x9e3779b97f4a7c15)) % xs.len() as u64) as usize]
}
fn cap(s: &str) -> String {
    let mut c = s.chars();
    match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() }
}
fn clean_topic(t: &str) -> String {
    t.trim().trim_end_matches(['?', '.', '!']).trim()
        .trim_start_matches("the ").trim().to_string()
}
fn topic_after(q: &str, markers: &[&str]) -> Option<String> {
    let l = lower(q);
    for m in markers {
        if let Some(i) = l.find(m) {
            let t = clean_topic(&q[i + m.len()..]);
            // Cut trailing instruction clauses.
            let t = t.split(" using ").next().unwrap_or(&t).to_string();
            let t = t.split(" based on ").next().unwrap_or(&t).to_string();
            if t.len() >= 3 { return Some(t); }
        }
    }
    None
}
fn sentences(text: &str) -> Vec<String> {
    text.split(['.', '!', '?', '\n'])
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() > 25)
        .collect()
}
fn keywords(topic: &str) -> Vec<String> {
    topic.to_lowercase().split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 3 && !matches!(*w, "with"|"from"|"that"|"this"|"about"|"their"|"there"))
        .map(|w| w.to_string()).collect()
}

// ---------- Long-form composition ----------
pub struct Outline { pub topic: String, pub sections: Vec<&'static str> }
pub fn outline(topic: &str) -> Outline {
    Outline { topic: topic.to_string(),
        sections: vec!["Framing", "How it works", "Evidence and grounding",
                       "Trade-offs and failure modes", "Implications", "Conclusion"] }
}

/// Compose outline -> sections. `sources` are retrieved/supplied docs;
/// grounded sentences carry [n] citations into that list.
pub fn compose_longform(topic: &str, sources: &[String]) -> (String, f32) {
    let seed = hash_seed(topic);
    // Automatic grounding: caller sources (local corpus/KG/web
    // snippets) BM25-ranked; hand-checked KB appended when it matches.
    let mut all_sources: Vec<String> = sources.to_vec();
    let kb_used = if let Some(kb) = kb_grounding(topic) {
        all_sources.push(kb); true
    } else { false };
    let grounded = select_grounded_sentences(topic, &all_sources, 12);
    let has_sources = !grounded.is_empty();
    let o = outline(topic);
    let mut out = format!("# {}\n\n", cap(topic));
    out += &format!("{} {}\n\n",
        pick(seed, 1, &["This piece works through", "What follows examines", "Here is a structured look at"]),
        topic);
    out += &format!("Outline: {}.\n\n", o.sections.join(" → "));
    let mut gi = 0usize;
    let mut take = |n: usize, gi: &mut usize| -> String {
        let mut s = String::new();
        for _ in 0..n {
            if *gi < grounded.len() {
                let (sent, cite) = &grounded[*gi];
                s += &format!("{} [{}]. ", cap(sent.trim_end_matches('.')), cite);
                *gi += 1;
            }
        }
        s
    };
    // Framing
    out += &format!("## Framing\n\nThe central question with {} is not whether it matters, but under what conditions it works, what it costs, and where it breaks. {} Framing it that way separates the mechanism from the marketing: claims about {} should be judged by measurable behaviour, not by analogy.\n\n",
        topic, take(2, &mut gi), topic);
    // How it works
    out += &format!("## How it works\n\n{}Mechanically, {} decomposes into inputs, a transformation, and outputs whose quality can be checked independently. The useful mental model is a pipeline: each stage either preserves information, adds structure, or discards detail, and the discards are where most failures hide. Tracing one concrete example end to end usually reveals more than any summary statistic. {}\n\n",
        take(3, &mut gi), topic, analogy_for(topic));
    // Evidence
    if has_sources {
        out += &format!("## Evidence and grounding\n\n{}Those are the load-bearing facts available here; anything beyond them would be speculation, so the analysis below stays conditional where the sources run out.\n\n", take(4, &mut gi));
    } else {
        out += "## Evidence and grounding\n\nNo sources were supplied or retrieved for this topic, so this section is deliberately a checklist rather than a claim set: what primary evidence exists, who measured it, on what scale, and what would falsify the optimistic reading? Treat any uncited number about this topic with suspicion until those questions have answers.\n\n";
    }
    // Trade-offs
    out += &format!("## Trade-offs and failure modes\n\n{}Every approach to {} trades something away — speed against accuracy, generality against control, simplicity against ceiling. The failure modes worth planning for are the quiet ones: silent degradation, edge cases that only appear at scale, and incentives that reward looking correct over being correct. A design that names its trade-offs explicitly is usually more trustworthy than one that claims none.\n\n",
        take(2, &mut gi), topic);
    // Implications
    out += &format!("## Implications\n\n{}If the mechanism holds, the second-order effects matter more than the first: who gains leverage, what becomes cheap that was expensive, and which existing safeguards assumed the old cost structure. Those implications, not the headline capability, decide whether {} is a tool, a platform, or a liability.\n\n",
        take(1, &mut gi), topic);
    // Conclusion
    out += &format!("## Conclusion\n\n{} rewards a conditional verdict: promising where its mechanism matches the problem, risky where it is stretched past its evidence. The next step is a small, measurable test — one concrete case, checked against ground truth — rather than a bigger argument.\n",
        cap(topic));
    // Compositional prose from triples stated in sources, if any.
    let triples: Vec<Triple> = all_sources.iter().flat_map(|d| parse_triples(d)).collect();
    if triples.len() >= 2 {
        out += &format!("\n## Connected facts\n\n{}\n", verbalize_triples(&triples));
    }
    if has_sources {
        out += &format!("\nSources: {} grounding document(s){}, cited inline as [n].\n",
            all_sources.len(), if kb_used { " (incl. hand-checked local knowledge base)" } else { "" });
    } else {
        out += "\nGrounding note: composed as an analytic scaffold without retrieved sources; factual specifics were not invented.\n";
    }
    // Web-summary sources: surface their URLs as the citation list.
    let urls: Vec<String> = all_sources.iter()
        .flat_map(|d| d.split_whitespace())
        .filter(|w| w.starts_with("http://") || w.starts_with("https://"))
        .map(|w| w.trim_end_matches(['.', ',', ')']).to_string())
        .collect();
    if !urls.is_empty() {
        out += &format!("Web sources: {}\n", urls.join(" · "));
    }
    // Self-critique revision + factuality check before output;
    // brain finalize still applies downstream in cascade/API.
    let (revised, crit) = self_critique_revise(&out, &all_sources);
    let fact = check_factuality(&revised, &all_sources);
    let mut final_text = revised;
    if fact.checked > 0 {
        final_text += &format!("Factuality check: {}/{} cited/numeric claim(s) supported by sources; self-critique quality {:.2}.\n",
            fact.supported, fact.checked, crit.quality);
    }
    let conf = if has_sources { 0.87 } else { 0.82 } - (1.0 - crit.quality) * 0.05;
    (final_text, conf)
}

// ---------- Opinion / argument graph ----------
#[derive(Debug, Clone)]
pub struct ArgumentGraph {
    pub claim: String,
    pub supporting: Vec<String>,
    pub opposing: Vec<String>,
    pub criteria: Vec<String>,
}
pub fn argument_graph(question: &str) -> ArgumentGraph {
    let topic = topic_after(question, &["should i ", "should we ", "should you "])
        .or_else(|| topic_after(question, &["think about ", "opinion on ", "pros and cons of "]))
        .unwrap_or_else(|| clean_topic(question));
    ArgumentGraph {
        claim: topic.clone(),
        supporting: vec![
            format!("If {topic} solves a problem you actually have, the upside is concrete and testable rather than theoretical."),
            "Reversible, small-scale trials convert this from an opinion question into a measurement.".into(),
            "Early adoption compounds: skills and infrastructure built now stay useful even if the specific choice changes.".into(),
        ],
        opposing: vec![
            format!("If {topic} mostly solves a problem you do not have, its costs — time, money, complexity, lock-in — are paid for nothing."),
            "Opportunity cost is real: the same effort spent on the current approach often wins quietly.".into(),
            "Failure modes are usually discovered late, after commitment makes retreat expensive.".into(),
        ],
        criteria: vec![
            "Does it address a measured bottleneck, or an imagined one?".into(),
            "What is the total cost including maintenance and exit?".into(),
            "Can you trial it reversibly and measure the result?".into(),
            "What breaks first at 10x scale or under adversarial conditions?".into(),
        ],
    }
}
pub fn compose_opinion(question: &str) -> (String, f32) {
    let g = argument_graph(question);
    let mut out = format!("Short answer: it depends on criteria, not vibes — here is the argument graph for \"{}\".\n\n**The case for**\n", g.claim);
    for s in &g.supporting { out += &format!("- {s}\n"); }
    out += "\n**The case against**\n";
    for s in &g.opposing { out += &format!("- {s}\n"); }
    out += "\n**Deciding criteria**\n";
    for c in &g.criteria { out += &format!("- {c}\n"); }
    out += "\n**Conditional recommendation:** if the first criterion is clearly yes and a reversible trial is possible, trial it small and measure; if either is no, defer and spend the effort on the measured bottleneck instead. Anyone giving you an unconditional answer here is selling something.\n";
    (out, 0.83)
}

// ---------- Creative writing ----------
pub fn compose_story(prompt: &str) -> (String, f32) {
    let seed = hash_seed(prompt);
    let subject = topic_after(prompt, &["story about ", "tale about ", "scene about ", "about "])
        .unwrap_or_else(|| "a keeper of small, forgotten things".into());
    let name = pick(seed, 2, &["Mara", "Juno", "Ellis", "Noor", "Tomas", "Ivy"]);
    let place = pick(seed, 3, &["a town where the clocks ran backwards on Tuesdays",
        "a lighthouse that guided ships through fog that had not formed yet",
        "a market that only opened during eclipses",
        "a library whose books rewrote their endings at night"]);
    let object = pick(seed, 4, &["a brass key with no matching lock",
        "a letter addressed to tomorrow", "a seed that hummed in the dark",
        "a map whose roads moved when unobserved"]);
    let text = format!(
"# {subject_title}\n\n{name} lived in {place}, and for years that had been enough. Then, on the morning the story of {subject} truly begins, {name} found {object}.\n\n\
\"You shouldn't touch that,\" said the oldest person {name} knew, which is how {name} knew it mattered. The first attempt to understand it failed the way first attempts do: confidently, and in public. The second failed quietly, which hurt more and taught more.\n\n\
What changed was not the object but the question. Instead of asking what it was for, {name} asked who it was for — and the answer pointed back at {subject}, at everything the town had agreed not to discuss. That night {name} made the choice the story had been circling since its first line: not the safe one, not the glorious one, but the honest one.\n\n\
By morning, {place} looked the same, which is how real change usually looks. But {name} carried {object} openly now, and other people had started, one by one, to ask better questions too.\n",
        subject_title = cap(&subject));
    (text, 0.84)
}
pub fn compose_poem(prompt: &str) -> (String, f32) {
    let seed = hash_seed(prompt);
    let subject = topic_after(prompt, &["poem about ", "haiku about ", "song about ", "about "])
        .unwrap_or_else(|| "the turning season".into());
    if lower(prompt).contains("haiku") {
        let a = pick(seed, 5, &["cold light on still water", "first frost on the gate", "dusk settles softly"]);
        let b = pick(seed, 6, &["the world holds its breath a while", "something old remembers spring", "a single bird crosses over"]);
        let c = pick(seed, 7, &["morning, anyway", "and still, we begin", "the kettle sings"]);
        return (format!("{a}\n{b}\n{c}\n\n— on {subject}\n"), 0.84);
    }
    let text = format!(
"On {subject}\n\n\
They told us {subject} would arrive like weather,\n\
all at once and impossible to argue with.\n\
Instead it came like a habit —\n\
small, repeated, easy to miss\n\
until the day we looked up\n\
and the whole sky had changed its mind.\n\n\
So keep the door unlatched.\n\
Keep a chair for the unexpected.\n\
What is coming has already begun;\n\
it is only waiting for us to notice.\n");
    (text, 0.84)
}

// ---------- Multi-hop graph reasoning ----------
#[derive(Debug, Clone)]
pub struct Triple { pub subject: String, pub relation: String, pub object: String }
pub fn parse_triples(text: &str) -> Vec<Triple> {
    let rels = [" is the parent of ", " is parent of ", " works at ", " lives in ",
        " is located in ", " belongs to ", " is a ", " is an ", " is ",
        " has ", " owns ", " leads ", " founded ", " orbits ", " contains "];
    let mut out = Vec::new();
    for sent in text.split(['.', ';', '\n']) {
        let s = sent.trim().trim_end_matches('?');
        if s.len() < 8 { continue; }
        let sl = lower(s);
        for r in rels {
            if let Some(i) = sl.find(r) {
                let subj = s[..i].trim().trim_start_matches("Facts:").trim().to_string();
                let obj = s[i + r.len()..].trim().to_string();
                if subj.len() >= 2 && obj.len() >= 2 && subj.split_whitespace().count() <= 5 {
                    out.push(Triple { subject: subj, relation: r.trim().to_string(), object: obj });
                }
                break;
            }
        }
    }
    out
}
/// BFS shortest chain between two entities over parsed triples.
pub fn multihop_path(triples: &[Triple], from: &str, to: &str) -> Option<Vec<Triple>> {
    let norm = |s: &str| s.to_lowercase();
    let mut adj: HashMap<String, Vec<(String, Triple)>> = HashMap::new();
    for t in triples {
        adj.entry(norm(&t.subject)).or_default().push((norm(&t.object), t.clone()));
        adj.entry(norm(&t.object)).or_default().push((norm(&t.subject), t.clone()));
    }
    let (start, goal) = (norm(from), norm(to));
    let mut prev: HashMap<String, (String, Triple)> = HashMap::new();
    let mut seen: HashSet<String> = HashSet::from([start.clone()]);
    let mut queue = VecDeque::from([start.clone()]);
    while let Some(cur) = queue.pop_front() {
        if cur == goal { break; }
        for (next, edge) in adj.get(&cur).cloned().unwrap_or_default() {
            if seen.insert(next.clone()) {
                prev.insert(next.clone(), (cur.clone(), edge));
                queue.push_back(next);
            }
        }
    }
    if !prev.contains_key(&goal) && start != goal { return None; }
    let mut path = Vec::new();
    let mut cur = goal;
    while cur != start {
        let (p, edge) = prev.get(&cur)?.clone();
        path.push(edge);
        cur = p;
    }
    path.reverse();
    Some(path)
}
pub fn compose_multihop(query: &str, sources: &[String]) -> Option<(String, f32)> {
    let mut triples = parse_triples(query);
    for s in sources { triples.extend(parse_triples(s)); }
    if triples.len() < 2 { return None; }
    // Entities mentioned in the question part (after last '?'-less tail).
    let qpart = query.rsplit(['.', ';']).next().unwrap_or(query);
    let entities: Vec<String> = {
        let mut v: Vec<String> = Vec::new();
        for t in &triples {
            for e in [&t.subject, &t.object] {
                if lower(qpart).contains(&lower(e)) && !v.contains(e) { v.push(e.clone()); }
            }
        }
        v
    };
    if entities.len() >= 2 {
        if let Some(path) = multihop_path(&triples, &entities[0], &entities[1]) {
            let mut out = format!("Multi-hop chain ({} hop(s)) from {} to {}:\n",
                path.len(), entities[0], entities[1]);
            for (i, t) in path.iter().enumerate() {
                out += &format!("{}. {} {} {}\n", i + 1, t.subject, t.relation, t.object);
            }
            out += &format!("\nTherefore {} connects to {} through {} intermediate step(s); each hop is a stated fact, not an inference.\n",
                entities[0], entities[1], path.len().saturating_sub(1));
            return Some((out, 0.9));
        }
    }
    // Single-entity: walk its reachable chain.
    if let Some(start) = entities.first() {
        let mut chain = vec![start.clone()];
        let mut cur = start.clone();
        for _ in 0..6 {
            match triples.iter().find(|t| lower(&t.subject) == lower(&cur)
                && !chain.iter().any(|c| lower(c) == lower(&t.object))) {
                Some(t) => { chain.push(t.object.clone()); cur = t.object.clone(); }
                None => break,
            }
        }
        if chain.len() >= 3 {
            return Some((format!("Following the stated facts from {}: {}.\nEach arrow is a given fact; the conclusion is the end of the chain, {}.\n",
                start, chain.join(" → "), chain.last().unwrap()), 0.88));
        }
    }
    None
}

// ---------- Code generation breadth ----------
fn code_lang(q: &str) -> &'static str {
    let l = lower(q);
    for (name, key) in [("python","python"),("rust","rust"),("javascript","javascript"),
        ("typescript","typescript"),("go","golang"),("java","java"),("c++","c++"),("c"," in c ")] {
        if l.contains(key) { return name; }
    }
    if l.contains(" in go") || l.contains(" go ") { return "go"; }
    "python"
}
/// (task keywords, python, rust, javascript) templates; other
/// languages get the closest template with a note.
fn code_templates() -> Vec<(&'static [&'static str], &'static str, &'static str, &'static str)> {
    vec![
    (&["fibonacci"], "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
     "fn fibonacci(n: u64) -> u64 {\n    let (mut a, mut b) = (0u64, 1u64);\n    for _ in 0..n { let t = a + b; a = b; b = t; }\n    a\n}\n",
     "function fibonacci(n){let a=0,b=1;for(let i=0;i<n;i++){[a,b]=[b,a+b];}return a;}\n"),
    (&["factorial"], "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\n",
     "fn factorial(n: u64) -> u64 { (2..=n).product() }\n",
     "function factorial(n){let r=1;for(let i=2;i<=n;i++)r*=i;return r;}\n"),
    (&["prime"], "def is_prime(n):\n    if n < 2: return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0: return False\n        i += 1\n    return True\n",
     "fn is_prime(n: u64) -> bool {\n    if n < 2 { return false; }\n    let mut i = 2;\n    while i * i <= n { if n % i == 0 { return false; } i += 1; }\n    true\n}\n",
     "function isPrime(n){if(n<2)return false;for(let i=2;i*i<=n;i++)if(n%i===0)return false;return true;}\n"),
    (&["palindrome"], "def is_palindrome(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]\n",
     "fn is_palindrome(s: &str) -> bool {\n    let t: Vec<char> = s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect();\n    t.iter().eq(t.iter().rev())\n}\n",
     "function isPalindrome(s){const t=s.toLowerCase().replace(/[^a-z0-9]/g,'');return t===[...t].reverse().join('');}\n"),
    (&["fizzbuzz"], "for i in range(1, 101):\n    print('FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else i)\n",
     "fn main() {\n    for i in 1..=100 {\n        match (i % 3, i % 5) {\n            (0, 0) => println!(\"FizzBuzz\"),\n            (0, _) => println!(\"Fizz\"),\n            (_, 0) => println!(\"Buzz\"),\n            _ => println!(\"{i}\"),\n        }\n    }\n}\n",
     "for(let i=1;i<=100;i++)console.log(i%15===0?'FizzBuzz':i%3===0?'Fizz':i%5===0?'Buzz':i);\n"),
    (&["binary search"], "def binary_search(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if xs[mid] == target: return mid\n        if xs[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1\n",
     "fn binary_search(xs: &[i64], target: i64) -> Option<usize> {\n    let (mut lo, mut hi) = (0usize, xs.len());\n    while lo < hi {\n        let mid = (lo + hi) / 2;\n        match xs[mid].cmp(&target) {\n            std::cmp::Ordering::Less => lo = mid + 1,\n            std::cmp::Ordering::Greater => hi = mid,\n            std::cmp::Ordering::Equal => return Some(mid),\n        }\n    }\n    None\n}\n",
     "function binarySearch(xs,target){let lo=0,hi=xs.length-1;while(lo<=hi){const m=(lo+hi)>>1;if(xs[m]===target)return m;xs[m]<target?lo=m+1:hi=m-1;}return -1;}\n"),
    (&["quicksort","quick sort"], "def quicksort(xs):\n    if len(xs) <= 1: return xs\n    p = xs[len(xs) // 2]\n    return quicksort([x for x in xs if x < p]) + [x for x in xs if x == p] + quicksort([x for x in xs if x > p])\n",
     "fn quicksort(xs: &mut [i64]) {\n    if xs.len() <= 1 { return; }\n    let pivot = xs[xs.len() / 2];\n    let mut i = 0;\n    for j in 0..xs.len() { if xs[j] < pivot { xs.swap(i, j); i += 1; } }\n    let (left, right) = xs.split_at_mut(i.max(1));\n    quicksort(left); quicksort(right);\n}\n",
     "function quicksort(xs){if(xs.length<=1)return xs;const p=xs[xs.length>>1];return[...quicksort(xs.filter(x=>x<p)),...xs.filter(x=>x===p),...quicksort(xs.filter(x=>x>p))];}\n"),
    (&["breadth","bfs"], "from collections import deque\ndef bfs(graph, start):\n    seen, order, q = {start}, [], deque([start])\n    while q:\n        node = q.popleft(); order.append(node)\n        for nxt in graph.get(node, []):\n            if nxt not in seen:\n                seen.add(nxt); q.append(nxt)\n    return order\n",
     "use std::collections::{HashMap, HashSet, VecDeque};\nfn bfs(graph: &HashMap<i64, Vec<i64>>, start: i64) -> Vec<i64> {\n    let (mut seen, mut order, mut q) = (HashSet::from([start]), Vec::new(), VecDeque::from([start]));\n    while let Some(node) = q.pop_front() {\n        order.push(node);\n        for &nxt in graph.get(&node).map(|v| &v[..]).unwrap_or(&[]) {\n            if seen.insert(nxt) { q.push_back(nxt); }\n        }\n    }\n    order\n}\n",
     "function bfs(graph,start){const seen=new Set([start]),order=[],q=[start];while(q.length){const n=q.shift();order.push(n);for(const x of graph[n]||[])if(!seen.has(x)){seen.add(x);q.push(x);}}return order;}\n"),
    (&["lru","cache"], "from collections import OrderedDict\nclass LRU:\n    def __init__(self, cap):\n        self.cap, self.d = cap, OrderedDict()\n    def get(self, k):\n        if k not in self.d: return None\n        self.d.move_to_end(k); return self.d[k]\n    def put(self, k, v):\n        self.d[k] = v; self.d.move_to_end(k)\n        if len(self.d) > self.cap: self.d.popitem(last=False)\n",
     "// Use the `lru` crate, or: HashMap + VecDeque order list.\nuse std::collections::{HashMap, VecDeque};\nstruct Lru<K, V> { cap: usize, map: HashMap<K, V>, order: VecDeque<K> }\n",
     "class LRU{constructor(cap){this.cap=cap;this.d=new Map();}get(k){if(!this.d.has(k))return undefined;const v=this.d.get(k);this.d.delete(k);this.d.set(k,v);return v;}put(k,v){this.d.delete(k);this.d.set(k,v);if(this.d.size>this.cap)this.d.delete(this.d.keys().next().value);}}\n"),
    (&["debounce"], "import threading\ndef debounce(fn, wait):\n    timer = [None]\n    def wrapped(*args, **kw):\n        if timer[0]: timer[0].cancel()\n        timer[0] = threading.Timer(wait, fn, args, kw)\n        timer[0].start()\n    return wrapped\n",
     "// Debounce via a generation counter + delayed task on your runtime;\n// std-only sketch: spawn a thread that sleeps, then checks generation.\nuse std::sync::atomic::{AtomicU64, Ordering};\nstatic GEN: AtomicU64 = AtomicU64::new(0);\nfn debounce<F: FnOnce() + Send + 'static>(wait_ms: u64, f: F) {\n    let gen = GEN.fetch_add(1, Ordering::SeqCst) + 1;\n    std::thread::spawn(move || {\n        std::thread::sleep(std::time::Duration::from_millis(wait_ms));\n        if GEN.load(Ordering::SeqCst) == gen { f(); }\n    });\n}\n",
     "function debounce(fn,wait){let t;return(...a)=>{clearTimeout(t);t=setTimeout(()=>fn(...a),wait);};}\n"),
    (&["reverse a string","reverse string"], "def reverse_string(s):\n    return s[::-1]\n",
     "fn reverse_string(s: &str) -> String { s.chars().rev().collect() }\n",
     "function reverseString(s){return [...s].reverse().join('');}\n"),
    (&["word count","count words"], "from collections import Counter\ndef word_count(text):\n    return Counter(text.lower().split())\n",
     "use std::collections::HashMap;\nfn word_count(text: &str) -> HashMap<String, usize> {\n    let mut m = HashMap::new();\n    for w in text.to_lowercase().split_whitespace() { *m.entry(w.to_string()).or_insert(0) += 1; }\n    m\n}\n",
     "function wordCount(text){const m={};for(const w of text.toLowerCase().split(/\\s+/))m[w]=(m[w]||0)+1;return m;}\n"),
    (&["merge sort","mergesort"], "def merge_sort(xs):\n    if len(xs) <= 1: return xs\n    mid = len(xs) // 2\n    left, right = merge_sort(xs[:mid]), merge_sort(xs[mid:])\n    out, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]: out.append(left[i]); i += 1\n        else: out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]\n",
     "fn merge_sort(xs: &[i64]) -> Vec<i64> {\n    if xs.len() <= 1 { return xs.to_vec(); }\n    let mid = xs.len() / 2;\n    let (left, right) = (merge_sort(&xs[..mid]), merge_sort(&xs[mid..]));\n    let (mut out, mut i, mut j) = (Vec::new(), 0, 0);\n    while i < left.len() && j < right.len() {\n        if left[i] <= right[j] { out.push(left[i]); i += 1; } else { out.push(right[j]); j += 1; }\n    }\n    out.extend_from_slice(&left[i..]); out.extend_from_slice(&right[j..]); out\n}\n",
     "function mergeSort(xs){if(xs.length<=1)return xs;const m=xs.length>>1,L=mergeSort(xs.slice(0,m)),R=mergeSort(xs.slice(m)),out=[];let i=0,j=0;while(i<L.length&&j<R.length)out.push(L[i]<=R[j]?L[i++]:R[j++]);return out.concat(L.slice(i),R.slice(j));}\n"),
    (&["depth-first","dfs"], "def dfs(graph, start):\n    seen, order, stack = set(), [], [start]\n    while stack:\n        node = stack.pop()\n        if node in seen: continue\n        seen.add(node); order.append(node)\n        stack.extend(graph.get(node, []))\n    return order\n",
     "use std::collections::{HashMap, HashSet};\nfn dfs(graph: &HashMap<i64, Vec<i64>>, start: i64) -> Vec<i64> {\n    let (mut seen, mut order, mut stack) = (HashSet::new(), Vec::new(), vec![start]);\n    while let Some(node) = stack.pop() {\n        if !seen.insert(node) { continue; }\n        order.push(node);\n        if let Some(ns) = graph.get(&node) { stack.extend(ns.iter().copied()); }\n    }\n    order\n}\n",
     "function dfs(graph,start){const seen=new Set(),order=[],stack=[start];while(stack.length){const n=stack.pop();if(seen.has(n))continue;seen.add(n);order.push(n);stack.push(...(graph[n]||[]));}return order;}\n"),
    (&["dijkstra"], "import heapq\ndef dijkstra(graph, start):\n    dist = {start: 0}; pq = [(0, start)]\n    while pq:\n        d, node = heapq.heappop(pq)\n        if d > dist.get(node, float('inf')): continue\n        for nxt, w in graph.get(node, []):\n            nd = d + w\n            if nd < dist.get(nxt, float('inf')):\n                dist[nxt] = nd; heapq.heappush(pq, (nd, nxt))\n    return dist\n",
     "use std::collections::{BinaryHeap, HashMap};\nuse std::cmp::Reverse;\nfn dijkstra(graph: &HashMap<i64, Vec<(i64, i64)>>, start: i64) -> HashMap<i64, i64> {\n    let mut dist = HashMap::from([(start, 0)]);\n    let mut pq = BinaryHeap::from([Reverse((0, start))]);\n    while let Some(Reverse((d, node))) = pq.pop() {\n        if d > *dist.get(&node).unwrap_or(&i64::MAX) { continue; }\n        for &(nxt, w) in graph.get(&node).map(|v| &v[..]).unwrap_or(&[]) {\n            let nd = d + w;\n            if nd < *dist.get(&nxt).unwrap_or(&i64::MAX) {\n                dist.insert(nxt, nd); pq.push(Reverse((nd, nxt)));\n            }\n        }\n    }\n    dist\n}\n",
     "function dijkstra(graph,start){const dist={[start]:0},pq=[[0,start]];while(pq.length){pq.sort((a,b)=>a[0]-b[0]);const[d,n]=pq.shift();if(d>(dist[n]??Infinity))continue;for(const[x,w]of graph[n]||[]){const nd=d+w;if(nd<(dist[x]??Infinity)){dist[x]=nd;pq.push([nd,x]);}}}return dist;}\n"),
    (&["two sum","two-sum"], "def two_sum(xs, target):\n    seen = {}\n    for i, x in enumerate(xs):\n        if target - x in seen: return (seen[target - x], i)\n        seen[x] = i\n    return None\n",
     "use std::collections::HashMap;\nfn two_sum(xs: &[i64], target: i64) -> Option<(usize, usize)> {\n    let mut seen = HashMap::new();\n    for (i, &x) in xs.iter().enumerate() {\n        if let Some(&j) = seen.get(&(target - x)) { return Some((j, i)); }\n        seen.insert(x, i);\n    }\n    None\n}\n",
     "function twoSum(xs,target){const seen=new Map();for(let i=0;i<xs.length;i++){if(seen.has(target-xs[i]))return[seen.get(target-xs[i]),i];seen.set(xs[i],i);}return null;}\n"),
    (&["anagram"], "from collections import Counter\ndef is_anagram(a, b):\n    return Counter(a.lower()) == Counter(b.lower())\n",
     "use std::collections::HashMap;\nfn is_anagram(a: &str, b: &str) -> bool {\n    let count = |s: &str| { let mut m = HashMap::new();\n        for c in s.to_lowercase().chars() { *m.entry(c).or_insert(0) += 1; } m };\n    count(a) == count(b)\n}\n",
     "function isAnagram(a,b){const norm=s=>[...s.toLowerCase()].sort().join('');return norm(a)===norm(b);}\n"),
    (&["flatten"], "def flatten(xs):\n    out = []\n    for x in xs:\n        out.extend(flatten(x) if isinstance(x, list) else [x])\n    return out\n",
     "// Rust: use an explicit stack over a nested enum, or:\nfn flatten<T: Clone>(xss: &[Vec<T>]) -> Vec<T> {\n    xss.iter().flat_map(|xs| xs.iter().cloned()).collect()\n}\n",
     "function flatten(xs){return xs.flat(Infinity);}\n"),
    (&["retry","backoff"], "import time\ndef retry(fn, attempts=3, base=0.5):\n    for i in range(attempts):\n        try:\n            return fn()\n        except Exception:\n            if i == attempts - 1: raise\n            time.sleep(base * 2 ** i)\n",
     "fn retry<T, E, F: FnMut() -> Result<T, E>>(mut f: F, attempts: u32) -> Result<T, E> {\n    let mut delay = std::time::Duration::from_millis(500);\n    for i in 0..attempts {\n        match f() {\n            Ok(v) => return Ok(v),\n            Err(e) if i + 1 == attempts => return Err(e),\n            Err(_) => { std::thread::sleep(delay); delay *= 2; }\n        }\n    }\n    unreachable!()\n}\n",
     "async function retry(fn,attempts=3,base=500){for(let i=0;;i++){try{return await fn();}catch(e){if(i>=attempts-1)throw e;await new Promise(r=>setTimeout(r,base*2**i));}}}\n"),
    (&["csv"], "import csv\ndef read_csv(path):\n    with open(path, newline='') as f:\n        return list(csv.DictReader(f))\n",
     "// std-only split (no quoted commas); use the `csv` crate for full RFC 4180.\nfn parse_csv(text: &str) -> Vec<Vec<String>> {\n    text.lines().map(|l| l.split(',').map(|s| s.trim().to_string()).collect()).collect()\n}\n",
     "function parseCsv(text){const[head,...rows]=text.trim().split('\\n');const keys=head.split(',');return rows.map(r=>Object.fromEntries(r.split(',').map((v,i)=>[keys[i],v])));}\n"),
    (&["http server","web server"], "from http.server import BaseHTTPRequestHandler, HTTPServer\nclass H(BaseHTTPRequestHandler):\n    def do_GET(self):\n        self.send_response(200); self.end_headers()\n        self.wfile.write(b'hello')\nHTTPServer(('127.0.0.1', 8080), H).serve_forever()\n",
     "// std-only minimal HTTP responder:\nuse std::io::Write;\nfn main() -> std::io::Result<()> {\n    let listener = std::net::TcpListener::bind(\"127.0.0.1:8080\")?;\n    for stream in listener.incoming() {\n        let mut s = stream?;\n        s.write_all(b\"HTTP/1.1 200 OK\\r\\nContent-Length: 5\\r\\n\\r\\nhello\")?;\n    }\n    Ok(())\n}\n",
     "const http=require('http');http.createServer((req,res)=>res.end('hello')).listen(8080);\n"),
    (&["read a file","read file"], "def read_file(path):\n    with open(path) as f:\n        return f.read()\n",
     "fn read_file(path: &str) -> std::io::Result<String> {\n    std::fs::read_to_string(path)\n}\n",
     "const fs=require('fs');function readFile(path){return fs.readFileSync(path,'utf8');}\n"),
    ]
}
pub fn compose_code(query: &str) -> Option<(String, f32)> {
    let l = lower(query);
    let is_code = ["write code", "write a function", "write a program", "implement",
        "code for", "function that", "program that", "how do i code"].iter().any(|m| l.contains(m));
    if !is_code { return None; }
    let lang = code_lang(query);
    for (keys, py, rs, js) in code_templates() {
        if keys.iter().any(|k| l.contains(k)) {
            let (code, fence, note): (&str, &str, String) = match lang {
                "rust" => (rs, "rust", String::new()),
                "javascript" | "typescript" => (js, "javascript", String::new()),
                "python" => (py, "python", String::new()),
                other => (py, "python", format!(
                    "\nNote: no exact {other} template in the pseudo tier; Python version shown — the algorithm ports directly.\n")),
            };
            return Some((format!("```{fence}\n{code}```{note}"), 0.88));
        }
    }
    // Generic scaffold for unlisted tasks: honest structure, not fake code.
    let task = topic_after(query, &["function that ", "program that ", "code for ", "implement "])
        .unwrap_or_else(|| "the requested task".into());
    Some((format!(
        "No exact template for \"{task}\" in the pseudo tier yet. Scaffold ({lang}):\n\n1. Parse/validate inputs; reject empty or out-of-range values explicitly.\n2. Core loop over the data once (O(n)) unless the task forces otherwise; keep state in one obvious place.\n3. Return the result; add a test with the smallest example, an empty input, and one edge case.\n\nGive me the input/output shape and I can fill this in exactly, or consult a configured model for evidence before composing the final answer.\n"), 0.81))
}


// ---------- Automatic retrieval grounding (BM25 + MMR) ----------
/// BM25 ranking of candidate documents against a topic. Used to
/// auto-ground long-form in whatever local corpus / KG text / web
/// snippets the caller supplies, instead of keyword counting.
pub fn rank_documents(topic: &str, docs: &[String]) -> Vec<(usize, f32)> {
    let q = keywords(topic);
    if q.is_empty() || docs.is_empty() { return Vec::new(); }
    let doc_toks: Vec<Vec<String>> = docs.iter()
        .map(|d| d.to_lowercase().split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 2).map(|w| w.to_string()).collect()).collect();
    let avg_len = doc_toks.iter().map(|t| t.len()).sum::<usize>() as f32
        / docs.len().max(1) as f32;
    // Document frequencies precomputed once per query term.
    let idfs: Vec<f32> = q.iter().map(|term| {
        let df = doc_toks.iter()
            .filter(|d| d.iter().any(|t| t.starts_with(term.as_str()))).count() as f32;
        (1.0 + (docs.len() as f32 - df + 0.5) / (df + 0.5)).ln().max(0.05)
    }).collect();
    let mut scored: Vec<(usize, f32)> = Vec::new();
    for (i, toks) in doc_toks.iter().enumerate() {
        let mut score = 0f32;
        for (term, idf) in q.iter().zip(&idfs) {
            let tf = toks.iter().filter(|t| t.starts_with(term.as_str())
                || term.starts_with(t.as_str())).count() as f32;
            if tf == 0.0 { continue; }
            let idf = *idf;
            let norm = 1.0 - 0.75 + 0.75 * (toks.len() as f32 / avg_len.max(1.0));
            score += idf * (tf * 2.2) / (tf + 1.2 * norm);
        }
        if score > 0.0 { scored.push((i, score)); }
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored
}

/// Select grounded sentences: BM25-ranked docs, then maximal-marginal-
/// relevance sentence picking so sections don't repeat near-duplicates.
pub fn select_grounded_sentences(topic: &str, sources: &[String], max: usize)
    -> Vec<(String, usize)>
{
    let ranked = rank_documents(topic, sources);
    let kws = keywords(topic);
    let mut cand: Vec<(f32, String, usize)> = Vec::new();
    for (rank, (doc_i, doc_score)) in ranked.into_iter().take(8).enumerate() {
        for (sent_i, s) in sentences(&sources[doc_i]).into_iter().enumerate() {
            let sl = s.to_lowercase();
            let hits = kws.iter().filter(|k| sl.contains(k.as_str())).count() as f32;
            // Top-ranked doc's opening sentences are on-topic even
            // when they use pronouns instead of repeating the keyword.
            if hits > 0.0 || (rank == 0 && sent_i < 3) {
                cand.push((doc_score * (0.5 + hits / kws.len().max(1) as f32), s, doc_i + 1));
            }
        }
    }
    cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let word_set = |s: &str| -> HashSet<String> {
        s.to_lowercase().split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 3).map(|w| w.to_string()).collect()
    };
    let mut chosen: Vec<(String, usize)> = Vec::new();
    let mut chosen_sets: Vec<HashSet<String>> = Vec::new();
    for (_, s, cite) in cand {
        if chosen.len() >= max { break; }
        let set = word_set(&s);
        // MMR diversity: skip sentences mostly covered by a chosen one.
        let redundant = chosen_sets.iter().any(|prev| {
            let inter = prev.intersection(&set).count() as f32;
            inter / set.len().max(1) as f32 > 0.65
        });
        if !redundant {
            chosen.push((s, cite));
            chosen_sets.push(set);
        }
    }
    chosen
}

// ---------- Hand-checked local knowledge base ----------
/// Curated, deliberately conservative general-knowledge entries.
/// Used as a grounding source (cited like any other) only when the
/// topic matches; never presented as retrieved web evidence.
fn knowledge_base() -> Vec<(&'static [&'static str], &'static str)> {
    vec![
    (&["photosynthesis"], "Photosynthesis is the process by which green plants, algae, and some bacteria convert light energy, water, and carbon dioxide into glucose and oxygen. It sustains nearly all life on Earth either directly or indirectly, and it is the source of most atmospheric oxygen."),
    (&["gravity", "gravitation"], "Gravity is the attraction between masses; in general relativity it is described as the curvature of spacetime caused by mass and energy. Near Earth's surface it accelerates falling objects at about 9.8 metres per second squared, neglecting air resistance."),
    (&["evolution", "natural selection"], "Evolution is change in the heritable characteristics of populations over generations, driven by mutation, recombination, genetic drift, and natural selection. Natural selection favours traits that increase reproductive success in a given environment, which is how adaptation accumulates without foresight."),
    (&["internet"], "The Internet is a global network of networks that exchange data using the TCP/IP protocol suite, routing packets across independent providers. The World Wide Web is one service running on it, built from HTTP, URLs, and HTML documents linked by hypertext."),
    (&["encryption", "cryptography"], "Encryption transforms readable data into ciphertext using a key, so that only holders of the correct key can recover the original. Modern systems combine fast symmetric ciphers for bulk data with public-key methods for exchanging keys and proving identity."),
    (&["climate"], "Earth's climate is driven by energy from the Sun balanced against infrared radiation escaping to space, with greenhouse gases slowing that escape. Increasing carbon dioxide and methane concentrations from fossil fuel use warm the surface and oceans, shifting weather patterns and sea level."),
    (&["electricity", "electric current"], "Electric current is the flow of electric charge, usually electrons through a conductor, driven by a voltage difference. Power in a circuit is voltage multiplied by current, and resistance converts electrical energy into heat."),
    (&["rust ownership", "ownership"], "Rust ownership is a compile-time discipline where each value has one owner, values are dropped when the owner goes out of scope, and borrowing is checked by the borrow checker. This prevents data races and use-after-free errors in safe code without a garbage collector."),
    (&["database"], "A database stores structured data so it can be queried and updated reliably, with indexes trading write cost and space for much faster lookups. Transactions group changes so they either all apply or none do, preserving consistency under crashes and concurrency."),
    (&["neural network"], "A neural network is a parameterized function composed of layers of weighted sums and nonlinearities, trained by adjusting weights to reduce a loss. Its capacity comes from composition: simple units combine into features, and features into decisions, at the cost of large training data and compute."),
    (&["battery", "batteries"], "A rechargeable battery stores energy chemically and releases it as electrical current, with capacity, cycle life, and safety traded against each other by chemistry. Lithium-ion cells dominate portable and vehicle use because of their high energy density, though they degrade with heat, age, and deep cycling."),
    (&["solar"], "Solar photovoltaic cells convert sunlight directly into electricity when photons free electrons in a semiconductor junction. Output varies with irradiance, temperature, and angle, so solar generation pairs naturally with storage or grid balancing."),
    (&["wind energy", "wind turbine"], "Wind turbines convert the kinetic energy of moving air into electricity, with available power rising with the cube of wind speed. Siting, grid connection, and variability management matter as much as the turbine itself."),
    (&["water cycle"], "The water cycle moves water between oceans, land, and atmosphere through evaporation, condensation, precipitation, and runoff. It redistributes both water and heat, and land use changes can alter local rainfall, flooding, and groundwater recharge."),
    (&["plate tectonics", "earthquake"], "Plate tectonics describes Earth's rigid outer shell as plates moving over a ductile mantle, driven by mantle convection and slab pull. Where plates collide, separate, or slide past each other, the result is mountains, volcanoes, and earthquakes."),
    (&["immune system"], "The immune system distinguishes self from non-self using innate defences that act quickly and adaptive defences that learn specific threats. Vaccines train the adaptive system with a safe preview of a pathogen so a real encounter is met with memory rather than a first response."),
    (&["antibiotic"], "Antibiotics kill or inhibit bacteria by targeting structures bacteria have and human cells lack, such as cell walls or bacterial ribosomes. They do not work on viruses, and overuse selects for resistant bacteria, which is why stewardship matters."),
    (&["relativity"], "Special relativity says the speed of light is constant for all observers, so time dilation and length contraction follow for objects moving near light speed. General relativity extends this: mass and energy curve spacetime, and that curvature is what we experience as gravity."),
    (&["quantum computing", "quantum computer"], "Quantum computers use qubits that can exist in superposition and become entangled, letting certain algorithms exploit interference to solve specific problems faster than classical machines. They are not faster at everything, and error correction remains the central engineering challenge."),
    (&["compiler"], "A compiler translates source code through lexing, parsing, semantic analysis, optimization, and code generation into machine code or bytecode. Each stage either preserves meaning while changing representation, or rejects programs whose meaning is ill-formed."),
    (&["operating system"], "An operating system manages hardware resources, schedules processes, enforces memory isolation, and provides filesystems and device drivers. Its core trade-off is protection versus performance: every boundary crossing costs time but contains failures."),
    (&["dna", "genome"], "DNA stores hereditary information as a sequence of four bases, read in triplets that specify amino acids for building proteins. Copying errors, called mutations, create variation; repair mechanisms keep the error rate low but not zero."),
    (&["black hole"], "A black hole is a region where gravity is so strong that nothing, including light, can escape from inside its event horizon. Black holes form from collapsed massive stars and grow by accreting matter and merging with each other."),
    (&["tides", "tide"], "Tides are caused mainly by the Moon's gravity pulling differently on the near and far sides of Earth, producing two bulges of water. The Sun contributes a smaller effect, and local coastline shape decides the actual timing and height."),
    (&["forest", "forests"], "Forests store carbon in wood and soil, regulate local rainfall through transpiration, and support a large share of terrestrial species. Deforestation releases stored carbon and fragments habitats, effects that reforestation only partly reverses on human timescales."),
    (&["ocean", "oceans"], "Oceans cover most of Earth's surface, absorb a large share of excess heat and carbon dioxide, and drive weather through currents and evaporation. Warming and acidification stress marine ecosystems, especially coral reefs and shell-forming organisms."),
    ]
}
/// Matching KB entry as a grounding document, if any.
pub fn kb_grounding(topic: &str) -> Option<String> {
    let t = lower(topic);
    knowledge_base().into_iter()
        .find(|(keys, _)| keys.iter().any(|k| t.contains(k)))
        .map(|(_, text)| text.to_string())
}

// ---------- Compositional sentence generation from triples ----------
fn verbalize_relation(rel: &str) -> String {
    match rel {
        "is" => "is".into(),
        "is a" | "is an" => "is a kind of".into(),
        "works at" => "works at".into(),
        "lives in" => "lives in".into(),
        "is located in" => "is located in".into(),
        "belongs to" => "belongs to".into(),
        "has" => "has".into(),
        "owns" => "owns".into(),
        "leads" => "leads".into(),
        "founded" => "founded".into(),
        "orbits" => "orbits".into(),
        "contains" => "contains".into(),
        "is the parent of" | "is parent of" => "is a parent of".into(),
        other => other.to_string(),
    }
}
/// Turn a triple set into connected prose: grouped by subject,
/// with connectives, instead of a bare list.
pub fn verbalize_triples(triples: &[Triple]) -> String {
    if triples.is_empty() { return String::new(); }
    let connectives = ["", "That connects onward: ", "From there, ",
        "In turn, ", "And further, ", "Following that thread, "];
    let mut out = String::new();
    for (i, t) in triples.iter().take(8).enumerate() {
        let conn = connectives[i.min(connectives.len() - 1)];
        out += &format!("{}{} {} {}. ", conn, cap(&t.subject),
            verbalize_relation(&t.relation), t.object.trim_end_matches('.'));
    }
    out.trim().to_string()
}

// ---------- Analogy / metaphor engine ----------
/// Structural analogy: source domain + explicit mapping, so the
/// metaphor teaches the mechanism instead of decorating it.
pub fn analogy_for(topic: &str) -> String {
    let t = lower(topic);
    let table: &[(&[&str], &str)] = &[
        (&["internet", "network", "routing"],
         "Think of it as a postal system: packets are envelopes, routers are sorting offices, and protocols are the addressing conventions everyone agrees on so mail crosses networks nobody centrally owns. The mapping breaks where data copies for free and letters do not."),
        (&["encryption", "cryptography", "security"],
         "Think of it as a sealed envelope inside a locked box: the envelope hides contents, the lock proves only the key-holder opens it, and signatures are wax seals that show tampering. The mapping breaks because digital keys copy perfectly, so key management is the whole game."),
        (&["compiler", "translation", "language"],
         "Think of it as a translator who first checks grammar, then meaning, then rewrites for a new audience without changing what was said. Optimization is the editor tightening prose; the mapping breaks because a compiler must preserve meaning exactly, not approximately."),
        (&["database", "index", "storage"],
         "Think of it as a library with a card catalogue: the catalogue (index) costs effort to maintain but turns searching every shelf into a direct walk. Transactions are the rule that a book is either fully checked out or not at all."),
        (&["immune", "vaccine"],
         "Think of it as a security team with a photo wall: innate defences are guards who challenge anything unfamiliar, adaptive immunity keeps mugshots of past intruders, and a vaccine is a training drill with a harmless stand-in."),
        (&["electric", "circuit", "voltage"],
         "Think of it as water in pipes: voltage is pressure, current is flow rate, resistance is a narrow section, and a battery is a pump. The mapping breaks for alternating current and fields, but it predicts everyday circuit behaviour well."),
        (&["evolution", "selection"],
         "Think of it as a manuscript copied by hand for a thousand generations: small copying errors appear, editors keep the versions that read best in their environment, and no single author planned the final text."),
        (&["gravity", "orbit", "relativity"],
         "Think of it as a heavy ball denting a stretched sheet: smaller balls roll toward the dent not because they are pulled, but because the surface itself is curved. Orbits are paths that keep missing the centre."),
        (&["battery", "storage", "energy"],
         "Think of it as a water tower: charging pumps water up slowly, discharging lets it flow down on demand, and capacity is tank size while power is pipe width. Confusing those two is the most common storage mistake."),
        (&["neural", "learning", "model", "ai"],
         "Think of it as a mixing desk with millions of knobs: training nudges knobs so the output sounds closer to the target, and nobody labels what each knob means. The mapping breaks because the desk rewires its own channels as it learns."),
        (&["climate", "carbon", "warming"],
         "Think of it as a bathtub: emissions are the tap, natural absorption is a slow drain, and temperature tracks the water level, not the tap setting. Turning the tap down stops the rise; it does not quickly empty the tub."),
        (&["memory", "cache", "brain"],
         "Think of it as a desk beside a warehouse: the desk (cache) holds what you are using now, the warehouse (storage) holds everything, and the art is predicting what belongs on the desk. Every trip to the warehouse costs time."),
    ];
    for (keys, text) in table {
        if keys.iter().any(|k| t.contains(k)) { return text.to_string(); }
    }
    let seed = hash_seed(topic);
    let domain = pick(seed, 11, &["a thermostat", "a river delta", "a workshop",
        "an orchestra", "a garden", "a harbour"]);
    format!("Think of {topic} as {domain}: inputs arrive, something regulates or transforms them, feedback corrects drift, and outputs depend as much on the constraints as on the parts. The useful question the analogy raises is where the feedback loop is — and what happens when it saturates.")
}

// ---------- Factuality checker vs sources ----------
#[derive(Debug, Clone)]
pub struct FactualityReport {
    pub checked: usize,
    pub supported: usize,
    pub unsupported: Vec<String>,
}
impl FactualityReport {
    pub fn score(&self) -> f32 {
        if self.checked == 0 { 1.0 } else { self.supported as f32 / self.checked as f32 }
    }
}
fn content_words(s: &str) -> HashSet<String> {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 3
            && !matches!(*w, "this"|"that"|"with"|"from"|"have"|"will"|"would"|"there"|"their"|"which"|"about"))
        .map(|w| w.to_string()).collect()
}
fn numeric_tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
        .map(|t| t.trim_matches('.').to_string()).collect()
}
/// Check claim sentences (cited or numeric) against source support.
/// A claim is supported when its content words substantially overlap
/// the sources and every number in it appears in the sources.
pub fn check_factuality(text: &str, sources: &[String]) -> FactualityReport {
    let source_words: HashSet<String> = sources.iter()
        .flat_map(|d| content_words(d)).collect();
    let source_numbers: HashSet<String> = sources.iter()
        .flat_map(|d| numeric_tokens(d)).collect();
    let mut report = FactualityReport { checked: 0, supported: 0, unsupported: Vec::new() };
    let protected = {
        let b: Vec<char> = text.chars().collect();
        let mut t = String::new();
        for (i, c) in b.iter().enumerate() {
            if *c == '.' && i > 0 && i + 1 < b.len()
                && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit() {
                t.push('\u{1}');
            } else { t.push(*c); }
        }
        t
    };
    for sent in protected.split(['.', '\n']) {
        let restored = sent.replace('\u{1}', ".");
        let s = restored.trim();
        if s.len() < 30 || s.starts_with('#') { continue; }
        let cited = s.as_bytes().windows(3).any(|w| w[0]==b'[' && w[1].is_ascii_digit());
        // Citation markers [n] are not numeric claims.
        let stripped = {
            let mut t = String::new(); let mut depth = 0usize;
            for c in s.chars() {
                match c { '[' => depth += 1, ']' => depth = depth.saturating_sub(1),
                    _ if depth == 0 => t.push(c), _ => {} }
            }
            t
        };
        let nums = numeric_tokens(&stripped);
        if !cited && nums.is_empty() { continue; }
        report.checked += 1;
        let words = content_words(s);
        let overlap = if words.is_empty() { 0.0 } else {
            words.intersection(&source_words).count() as f32 / words.len() as f32
        };
        let numbers_ok = nums.iter().all(|n| source_numbers.contains(n));
        if numbers_ok && overlap >= 0.30 {
            report.supported += 1;
        } else {
            report.unsupported.push(s.to_string());
        }
    }
    report
}

// ---------- Self-critique revision loop ----------
#[derive(Debug, Clone)]
pub struct Critique {
    pub issues: Vec<String>,
    pub quality: f32,
}
pub fn critique(text: &str, sources: &[String]) -> Critique {
    let mut issues = Vec::new();
    let sents: Vec<String> = text.split(['.', '\n'])
        .map(|s| s.trim().to_lowercase()).filter(|s| s.len() > 40).collect();
    let mut seen = HashSet::new();
    let dupes = sents.iter().filter(|s| !seen.insert((*s).clone())).count();
    if dupes > 0 { issues.push(format!("{dupes} duplicated sentence(s)")); }
    let fact = check_factuality(text, sources);
    if !fact.unsupported.is_empty() {
        issues.push(format!("{} unsupported cited/numeric claim(s)", fact.unsupported.len()));
    }
    let words = text.split_whitespace().count();
    if words > 0 {
        let hedges = ["maybe", "perhaps", "possibly", "might"].iter()
            .map(|h| lower(text).matches(h).count()).sum::<usize>();
        if hedges * 100 / words > 3 { issues.push("over-hedged".into()); }
        let long_sents = text.split('.').filter(|s| s.split_whitespace().count() > 45).count();
        if long_sents > 2 { issues.push(format!("{long_sents} overlong sentence(s)")); }
    }
    let quality = (1.0 - 0.12 * issues.len() as f32).clamp(0.0, 1.0);
    Critique { issues, quality }
}
/// Revise: drop duplicated sentences and unsupported numeric claims,
/// collapse blank lines. Returns (revised, applied fixes).
pub fn revise(text: &str, sources: &[String]) -> (String, Vec<String>) {
    let fact = check_factuality(text, sources);
    let unsupported: HashSet<String> = fact.unsupported.iter()
        .map(|s| s.trim().to_lowercase()).collect();
    let mut fixes = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut out_lines: Vec<String> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            out_lines.push(line.to_string());
            continue;
        }
        // Sentence-level filtering within the line.
        let mut kept: Vec<String> = Vec::new();
        for part in line.split(". ") {
            let p = part.trim().trim_end_matches('.');
            if p.is_empty() { continue; }
            let key = p.to_lowercase();
            if unsupported.contains(&key) {
                fixes.push("removed unsupported claim".into());
                continue;
            }
            if p.len() > 40 && !seen.insert(key) {
                fixes.push("removed duplicate sentence".into());
                continue;
            }
            kept.push(p.to_string());
        }
        if !kept.is_empty() {
            out_lines.push(kept.join(". ") + ".");
        }
    }
    let mut revised = out_lines.join("\n");
    while revised.contains("\n\n\n") { revised = revised.replace("\n\n\n", "\n\n"); }
    (revised, fixes)
}
/// Critique→revise until stable (≤3 rounds); returns final text and
/// the critique of the final version.
pub fn self_critique_revise(text: &str, sources: &[String]) -> (String, Critique) {
    let mut current = text.to_string();
    for _ in 0..3 {
        let (revised, fixes) = revise(&current, sources);
        if fixes.is_empty() || revised == current { break; }
        current = revised;
    }
    let c = critique(&current, sources);
    (current, c)
}


// ---------- Dispatcher ----------
/// Returns (text, confidence, mechanism). Explicit shapes only.
pub fn answer(query: &str, sources: &[String]) -> Option<(String, f32, &'static str)> {
    let l = lower(query);
    // Multi-hop first: stated facts + question is exact reasoning.
    if l.contains("multi-hop") || l.contains("multihop")
        || (parse_triples(query).len() >= 2 && l.contains('?')) {
        if let Some((t, c)) = compose_multihop(query, sources) {
            return Some((t, c, "pseudo-multihop"));
        }
    }
    if let Some((t, c)) = compose_code(query) {
        return Some((t, c, "pseudo-codegen"));
    }
    let creative_story = ["write a story", "write me a story", "short story", "write a scene", "write a tale"]
        .iter().any(|m| l.contains(m));
    if creative_story {
        let (t, c) = compose_story(query);
        return Some((t, c, "pseudo-creative-story"));
    }
    if ["write a poem", "write me a poem", "haiku", "write a song"].iter().any(|m| l.contains(m)) {
        let (t, c) = compose_poem(query);
        return Some((t, c, "pseudo-creative-poem"));
    }
    if l.contains("analogy") || l.contains("metaphor for") {
        let topic = topic_after(query, &["analogy for ", "metaphor for ", "analogy to explain "])
            .unwrap_or_else(|| "the topic".into());
        return Some((analogy_for(&topic), 0.85, "pseudo-analogy"));
    }
    let opinion = ["should i ", "should we ", "what do you think", "your opinion",
        "pros and cons", "is it worth", "better than"].iter().any(|m| l.contains(m));
    if opinion {
        let (t, c) = compose_opinion(query);
        return Some((t, c, "pseudo-opinion-graph"));
    }
    let longform = ["write an essay", "write a report", "write an article", "essay about",
        "report on", "article about", "explain in detail", "in depth", "long-form",
        "long form", "detailed explanation", "write about"].iter().any(|m| l.contains(m));
    if longform {
        // Supplied sources after "sources:" count as grounding.
        let mut all: Vec<String> = sources.to_vec();
        if let Some(i) = l.find("sources:") {
            all.push(query[i + "sources:".len()..].to_string());
        }
        let topic = topic_after(query, &["essay about ", "report on ", "article about ",
            "explain in detail ", "explain ", "write about ", "about "])
            .unwrap_or_else(|| "the requested topic".into());
        let topic = topic.split(" sources:").next().unwrap_or(&topic).to_string();
        let (t, c) = compose_longform(&topic, &all);
        return Some((t, c, "pseudo-longform"));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn longform_grounded_cites_sources() {
        let src = vec!["Solar storage batteries store daytime energy for evening use and reduce grid peak demand significantly.".to_string(),
                       "Battery costs for solar storage have fallen while cycle life has improved across chemistries.".to_string()];
        let (t, c, m) = answer("Write an essay about solar storage batteries", &src).unwrap();
        assert_eq!(m, "pseudo-longform"); assert!(c > 0.85);
        assert!(t.contains("[1]") || t.contains("[2]"));
        assert!(t.contains("## Conclusion") && t.contains("Outline:"));
        assert!(t.len() > 1200);
    }
    #[test]
    fn longform_ungrounded_is_honest_scaffold() {
        let (t, c, _) = answer("Explain in detail quantum basket weaving", &[]).unwrap();
        assert!(t.contains("Grounding note")); assert!(c < 0.85);
        assert!(t.contains("## Trade-offs"));
    }
    #[test]
    fn opinion_is_multi_perspective() {
        let (t, _, m) = answer("Should I switch to a standing desk?", &[]).unwrap();
        assert_eq!(m, "pseudo-opinion-graph");
        assert!(t.contains("case for") && t.contains("case against"));
        assert!(t.contains("Conditional recommendation"));
    }
    #[test]
    fn story_and_poem_generate() {
        let (t, _, _) = answer("Write a story about a clockmaker", &[]).unwrap();
        assert!(t.len() > 500);
        let (p, _, _) = answer("Write a haiku about autumn rain", &[]).unwrap();
        assert_eq!(p.lines().count(), 5); // 3 lines + blank + attribution
    }
    #[test]
    fn multihop_chain_exact() {
        let q = "Ada works at Helix Labs. Helix Labs is located in Tacoma. Tacoma is in Washington. How does Ada connect to Washington?";
        let (t, c, m) = answer(q, &[]).unwrap();
        assert_eq!(m, "pseudo-multihop"); assert!(c >= 0.88);
        assert!(t.contains("Ada") && t.contains("Washington"));
    }
    #[test]
    fn code_breadth_languages() {
        for (q, fence) in [("Write a function that computes fibonacci in rust", "```rust"),
                           ("Write code for binary search in python", "```python"),
                           ("Implement quicksort in javascript", "```javascript"),
                           ("Write a program that does fizzbuzz", "```python")] {
            let (t, _, m) = answer(q, &[]).unwrap();
            assert_eq!(m, "pseudo-codegen"); assert!(t.contains(fence), "{q}: {t}");
        }
        let (t, c, _) = answer("Write a function that frobnicate widgets in go", &[]).unwrap();
        assert!(t.contains("Scaffold") && c < 0.85);
    }
    #[test]
    fn declines_plain_questions() {
        assert!(answer("What is the capital of France?", &[]).is_none());
        assert!(answer("hello there", &[]).is_none());
    }
    #[test]
    fn bm25_ranks_relevant_doc_first_and_mmr_dedupes() {
        let docs = vec![
            "Cooking rice needs water, heat, and patience for the grains.".to_string(),
            "Solar storage batteries store daytime solar energy for evening use.".to_string(),
            "Solar storage batteries store daytime solar energy for evening use.".to_string(),
            "Solar panels and storage batteries together cut evening grid demand.".to_string(),
        ];
        let ranked = rank_documents("solar storage batteries", &docs);
        assert!(ranked[0].0 >= 1);
        let sel = select_grounded_sentences("solar storage batteries", &docs, 6);
        assert!(sel.len() >= 2);
        let texts: Vec<&str> = sel.iter().map(|(s, _)| s.as_str()).collect();
        let mut uniq = texts.clone(); uniq.sort(); uniq.dedup();
        assert_eq!(texts.len(), uniq.len(), "MMR kept duplicates: {texts:?}");
    }
    #[test]
    fn kb_auto_grounds_known_topic() {
        let (t, c, _) = answer("Write an essay about photosynthesis", &[]).unwrap();
        assert!(t.contains("hand-checked local knowledge base"), "{t}");
        assert!(t.contains("[1]"));
        assert!(c > 0.82);
        assert!(kb_grounding("quantum basket weaving").is_none());
    }
    #[test]
    fn factuality_checker_flags_invented_numbers() {
        let sources = vec!["Battery cycle life improved across chemistries in recent testing.".to_string()];
        let text = "Battery cycle life improved across chemistries in recent testing [1]. \
                    Efficiency reached 97.4 percent in 2024 trials [1].";
        let r = check_factuality(text, &sources);
        assert_eq!(r.checked, 2);
        assert_eq!(r.supported, 1);
        assert_eq!(r.unsupported.len(), 1);
        let (revised, fixes) = revise(text, &sources);
        assert!(!revised.contains("97.4"), "{revised}");
        assert!(!fixes.is_empty());
    }
    #[test]
    fn self_critique_removes_duplicates() {
        let text = "This sentence is long enough to count as a real duplicated claim here. \
                    This sentence is long enough to count as a real duplicated claim here.";
        let (revised, crit) = self_critique_revise(text, &[]);
        assert_eq!(revised.matches("duplicated claim").count(), 1);
        assert!(crit.quality > 0.8);
    }
    #[test]
    fn analogy_and_triple_verbalization() {
        let (t, _, m) = answer("Give me an analogy for encryption", &[]).unwrap();
        assert_eq!(m, "pseudo-analogy");
        assert!(t.contains("sealed envelope"));
        let triples = parse_triples("Ada works at Helix Labs. Helix Labs is located in Tacoma.");
        let prose = verbalize_triples(&triples);
        assert!(prose.contains("Ada works at Helix Labs"));
        assert!(prose.contains("That connects onward"));
    }
    #[test]
    fn longform_reports_factuality_and_connected_facts() {
        let src = vec!["Ada works at Helix Labs. Helix Labs is located in Tacoma. \
                        Solar storage batteries store daytime energy for evening use in Tacoma homes.".to_string()];
        let (t, _, _) = answer("Write an essay about solar storage batteries", &src).unwrap();
        assert!(t.contains("Factuality check:"), "{t}");
        assert!(t.contains("Connected facts"), "{t}");
    }
    #[test]
    fn expanded_code_templates() {
        for (q, needle) in [
            ("Write a function that does merge sort in python", "merge_sort"),
            ("Implement dijkstra in rust", "dijkstra"),
            ("Write code for two sum in javascript", "twoSum"),
            ("Write a function that retries with backoff in python", "retry"),
            ("Write code to read a csv file in python", "DictReader"),
            ("Implement an http server in rust", "TcpListener"),
        ] {
            let (t, _, m) = answer(q, &[]).unwrap();
            assert_eq!(m, "pseudo-codegen");
            assert!(t.contains(needle), "{q}: {t}");
        }
    }
    #[test]
    fn bench_grounding() {
        let docs: Vec<String> = (0..50).map(|i|
            format!("Document {i} about solar storage batteries and grid energy systems today.")).collect();
        let start = std::time::Instant::now();
        let mut n = 0;
        for _ in 0..100 {
            let (t, _, _) = answer("Write an essay about solar storage batteries", &docs).unwrap();
            n += t.len();
        }
        assert!(n > 100_000);
        eprintln!("grounded longform bench: {:?} for 100 compositions", start.elapsed());
    }
    #[test]
    fn bench_composition() {
        let start = std::time::Instant::now();
        let mut n = 0;
        for _ in 0..200 {
            if answer("Write an essay about tidal energy storage", &[]).is_some() { n += 1; }
            if answer("Should we adopt a four day week?", &[]).is_some() { n += 1; }
        }
        assert_eq!(n, 400);
        eprintln!("longform bench: {:?} for 400 compositions", start.elapsed());
    }
}
