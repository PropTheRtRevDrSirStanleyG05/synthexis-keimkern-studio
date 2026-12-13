# Pseudo-AI conversational + coding focus

Stanley, 2026-12-12 21:14 PST: general conversational and coding are
the focus. This round deepens both pseudo-AI surfaces so the real
seed-generated AI is called less, without template-hijacking
open-ended work (that still escalates).

## Conversational (`src/conversational.rs::deep_answer`)

- **Entity/fact memory**: dog/cat/pet names, home, job, favorite
  color/food/movie/book/song, birthday, age, learning, goal,
  likes/dislikes — captured from natural phrasing, recalled on
  follow-up questions, summarized by "what do you know about me?".
- **Follow-ups/backchannel**: "tell me more", "go on", "interesting",
  "really?", "and you?" — bound to current topic/last answer.
- **Empathy/reflective listening**: tired, frustrated, anxious,
  stressed/overwhelmed, lonely, bored, sad, sick, stuck, excited,
  proud, bad/great day, passed/failed — coping suggestion + open
  question, crisis wording still fixed-template (988).
- **Persona consistency (honest pseudo-AI)**: not human, no feelings/
  consciousness, made by Stanley/STANBEYOND, no sleep/food/age,
  where it lives, learning/memory limits.
- **Topic shifts**: change subject, by the way, anyway — topic stack
  preserved for "what were we talking about?".
- **Clarification/correction**: "no, I meant X", "that's wrong",
  "I don't know", "maybe", decision framework (pros/cons/reversibility).
- **Recap/coherence**: "what did I just say?", "what did you just say?".
- **Smalltalk breadth**: time-of-day greetings, what's up, holidays,
  "can we just talk?", honest weather/clock declines (no live data).
- **Advice frameworks**: focus, study, habits, motivation,
  productivity, learning to code.
- **Apology/compliment/de-escalation**, plans acknowledgement.

## Coding (`src/pseudo_ai.rs::coding_answer`)

- **Multi-language templates**: ~24 tasks (hello, add, factorial,
  fibonacci, reverse string, palindrome, fizzbuzz, prime, even,
  sum/max list, count vowels, binary search, anagram, dedup,
  read/write file, HTTP GET, sort, loop, class, parse JSON,
  debounce) across Python, JavaScript, TypeScript, Rust, Go, Java,
  C++, C#, Ruby, PHP, Swift, Kotlin, Bash, SQL, HTML where sensible.
  Missing language variant returns the Python version labelled as
  such (lower confidence), never silently wrong-language code.
- **Explain code (extractive)**: structural breakdown of a pasted
  snippet — functions/params, classes, loops, conditionals, returns,
  imports, prints, language guess. No semantic invention.
- **Debug/error diagnosis**: NullPointer, IndexError, ModuleNotFound,
  borrow checker, segfault, stack overflow, syntax, name, type, key,
  permission, connection refused, CORS, 404/500, infinite loop,
  off-by-one — cause + concrete fix steps.
- **Refactor transforms**: rename identifier (word-boundary),
  strip debug prints, var→const/let.
- **Test generation**: pytest / Jest / cargo-test templates with
  known-case assertions for common functions (add, factorial,
  is_even, is_palindrome), placeholders otherwise.
- **Concepts**: recursion, closure, Big O + specific complexities,
  stack vs queue, hash map, TCP vs UDP, async/await, polymorphism/
  inheritance/encapsulation, API, pointer, thread vs process,
  caching, SQL joins, indexes, len(), variable/function, array vs
  list, exception, singleton/observer, Docker, git branch,
  merge vs rebase, HTTP methods/status codes.
- **Cheats**: git (undo commit, branch, stash, clone, merge, status),
  Docker (build/run/ps), bash (find, grep, chmod), SQL
  (select/count-group-by/insert/update/delete), regex
  (email, URL, hex color, date, phone, IP, password).

## Bench (`examples/pseudo_conv_code_bench.rs`)

8 multi-turn conversational scripts (44 turns) + 40 coding tasks +
17 held-out variants + 4 generation-wins declines, through the real
cascade + conversational engine with a stub expert (escalation =
miss, except generation-wins where escalation is correct).

- Before: conv 10/44, code 2/40, held-out 1/17, gen-decline 4/4.
- After: conv 44/44, code 40/40, held-out 17/17, gen-decline 4/4,
  resident ~159 KB cascade+conversational (templates accounted).

Honest limits: substring scoring on authored suites (held-out guards
overfit only partially); templates cover common tasks, not novel
program design; explain-code is structural, not semantic; empathy
is reflective templates, not understanding. Novel code, debugging
without an error/snippet, long-form and opinion escalate by design.
